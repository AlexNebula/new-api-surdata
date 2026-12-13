package service

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"strings"
	"sync/atomic"
	"time"

	"github.com/prometheus/common/expfmt"
)

const (
	inferenceSampleInterval = time.Second
	inferenceSampleMaxAge   = 5 * time.Second
	inferenceMetricsMaxSize = 4 << 20
)

type inferenceLoadConfig struct {
	MetricsPort         int     `json:"metrics_port"`
	MaxWaiting          int     `json:"max_waiting"`
	MaxRunning          int     `json:"max_running"`
	MaxQueueTimeSeconds float64 `json:"max_queue_time_seconds"`
}

type inferenceLoadSample struct {
	waiting, running     float64
	queueSum, queueCount float64
	observedAt           time.Time
	queueTime            float64
	queueObservedAt      time.Time
}

type inferenceLoadMonitor struct {
	config inferenceLoadConfig
	sample atomic.Pointer[inferenceLoadSample]
}

// The map is published at startup and remains read-only thereafter.
var inferenceLoadMonitors map[int]*inferenceLoadMonitor

// StartInferenceLoadMonitor configures optional per-channel sampling of local vLLM metrics.
func StartInferenceLoadMonitor(ctx context.Context, raw string) error {
	if strings.TrimSpace(raw) == "" {
		return nil
	}
	var configs map[int]inferenceLoadConfig
	decoder := json.NewDecoder(strings.NewReader(raw))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&configs); err != nil {
		return fmt.Errorf("invalid NEW_API_INFERENCE_LOAD_LIMITS: %w", err)
	}
	if err := decoder.Decode(new(any)); err != io.EOF || configs == nil {
		return fmt.Errorf("NEW_API_INFERENCE_LOAD_LIMITS must contain a single JSON object")
	}
	monitors := make(map[int]*inferenceLoadMonitor, len(configs))
	for id, cfg := range configs {
		if id <= 0 || cfg.MetricsPort <= 0 || cfg.MetricsPort > 65535 ||
			cfg.MaxWaiting < 0 || cfg.MaxRunning < 0 || cfg.MaxQueueTimeSeconds < 0 ||
			(cfg.MaxWaiting == 0 && cfg.MaxRunning == 0 && cfg.MaxQueueTimeSeconds == 0) {
			return fmt.Errorf("invalid NEW_API_INFERENCE_LOAD_LIMITS for channel %d", id)
		}
		monitors[id] = &inferenceLoadMonitor{config: cfg}
	}
	inferenceLoadMonitors = monitors

	client := &http.Client{
		Timeout:   500 * time.Millisecond,
		Transport: &http.Transport{MaxIdleConnsPerHost: 2},
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
	for _, monitor := range monitors {
		go monitor.poll(ctx, client)
	}
	return nil
}

func (m *inferenceLoadMonitor) poll(ctx context.Context, client *http.Client) {
	ticker := time.NewTicker(inferenceSampleInterval)
	defer ticker.Stop()
	url := fmt.Sprintf("http://127.0.0.1:%d/metrics", m.config.MetricsPort)
	for {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
		if err == nil {
			req.Header.Set("Accept", "text/plain; version=0.0.4")
			if resp, err := client.Do(req); err == nil {
				if resp.StatusCode == http.StatusOK {
					if next, err := readInferenceLoad(resp.Body, m.config.MaxQueueTimeSeconds > 0); err == nil {
						m.update(next, time.Now())
					}
				}
				resp.Body.Close()
			}
		}
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
	}
}

func readInferenceLoad(r io.Reader, requireQueueTime bool) (inferenceLoadSample, error) {
	var sample inferenceLoadSample
	body, err := io.ReadAll(io.LimitReader(r, inferenceMetricsMaxSize+1))
	if err != nil {
		return sample, err
	}
	if len(body) > inferenceMetricsMaxSize {
		return sample, fmt.Errorf("vLLM metrics response exceeds size limit")
	}
	var parser expfmt.TextParser
	families, err := parser.TextToMetricFamilies(bytes.NewReader(body))
	if err != nil {
		return sample, err
	}
	for name, dst := range map[string]*float64{
		"vllm:num_requests_waiting": &sample.waiting,
		"vllm:num_requests_running": &sample.running,
	} {
		family := families[name]
		if len(family.GetMetric()) == 0 {
			return sample, fmt.Errorf("missing gauge %s", name)
		}
		for _, metric := range family.GetMetric() {
			gauge := metric.GetGauge()
			if gauge == nil || !validInferenceMetric(gauge.GetValue()) {
				return sample, fmt.Errorf("invalid gauge %s", name)
			}
			*dst += gauge.GetValue()
		}
	}
	if requireQueueTime {
		family := families["vllm:request_queue_time_seconds"]
		if len(family.GetMetric()) == 0 {
			return sample, fmt.Errorf("missing queue time histogram")
		}
		for _, metric := range family.GetMetric() {
			h := metric.GetHistogram()
			if h == nil || !validInferenceMetric(h.GetSampleSum()) {
				return sample, fmt.Errorf("invalid queue time histogram")
			}
			sample.queueSum += h.GetSampleSum()
			sample.queueCount += float64(h.GetSampleCount())
		}
	}
	return sample, nil
}

func validInferenceMetric(value float64) bool {
	return value >= 0 && !math.IsInf(value, 0)
}

func (m *inferenceLoadMonitor) update(next inferenceLoadSample, now time.Time) {
	previous := m.sample.Load()
	next.observedAt = now
	if previous != nil && next.waiting > 0 && now.Sub(previous.observedAt) <= inferenceSampleMaxAge &&
		next.queueCount >= previous.queueCount && next.queueSum >= previous.queueSum {
		if next.queueCount > previous.queueCount {
			next.queueTime = (next.queueSum - previous.queueSum) / (next.queueCount - previous.queueCount)
			next.queueObservedAt = now
		} else {
			next.queueTime = previous.queueTime
			next.queueObservedAt = previous.queueObservedAt
		}
	}
	m.sample.Store(&next)
}

func (m *inferenceLoadMonitor) overloadReason(now time.Time) string {
	sample := m.sample.Load()
	if sample == nil || now.Sub(sample.observedAt) > inferenceSampleMaxAge {
		return ""
	}
	switch {
	case m.config.MaxWaiting > 0 && sample.waiting >= float64(m.config.MaxWaiting):
		return "inference_waiting_limit"
	case m.config.MaxRunning > 0 && sample.running >= float64(m.config.MaxRunning):
		return "inference_running_limit"
	case m.config.MaxQueueTimeSeconds > 0 && sample.waiting > 0 &&
		!sample.queueObservedAt.IsZero() && now.Sub(sample.queueObservedAt) <= inferenceSampleMaxAge &&
		sample.queueTime >= m.config.MaxQueueTimeSeconds:
		return "inference_queue_time_limit"
	default:
		return ""
	}
}

func InferenceOverloadReason(channelID int) string {
	if monitor := inferenceLoadMonitors[channelID]; monitor != nil {
		return monitor.overloadReason(time.Now())
	}
	return ""
}
