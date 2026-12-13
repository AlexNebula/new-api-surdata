package service

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/QuantumNous/new-api/relaykit/types"
	metrics "github.com/prometheus/client_model/go"
	"github.com/prometheus/common/expfmt"
)

const (
	InferenceOverloadCode   types.ErrorCode = "inference_replicas_overloaded"
	inferenceSampleInterval                 = time.Second
	inferenceSampleMaxAge                   = 5 * time.Second
	inferenceMetricsMaxSize                 = 4 << 20
)

type inferenceAvailability int

const (
	inferenceUnknown inferenceAvailability = iota
	inferenceAvailable
	inferenceFull
)

type inferenceLoadConfig struct {
	MetricsURL          string  `json:"metrics_url"`
	ExpectedEngines     int     `json:"expected_engines"`
	MetricsPort         int     `json:"metrics_port"`
	MaxWaiting          int     `json:"max_waiting"`
	MaxRunning          int     `json:"max_running"`
	MaxQueueTimeSeconds float64 `json:"max_queue_time_seconds"`
}

type inferenceLoadSample struct {
	waiting, running       float64
	hasWaiting, hasRunning bool
	queueSum, queueCount   float64
	hasQueueTime           bool
	queueTime              float64
	queueObservedAt        time.Time
}

type inferenceLoadSnapshot struct {
	engines map[string]inferenceLoadSample
	at      time.Time
}

type inferenceLoadMonitor struct {
	config inferenceLoadConfig
	sample atomic.Pointer[inferenceLoadSnapshot]
}

// The map is published at startup and remains read-only thereafter.
var inferenceLoadMonitors map[int]*inferenceLoadMonitor

// StartInferenceLoadMonitor configures optional per-channel vLLM metric sources.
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
		if id <= 0 || cfg.ExpectedEngines < 0 || cfg.MaxWaiting < 0 || cfg.MaxRunning < 0 || cfg.MaxQueueTimeSeconds < 0 ||
			(cfg.MaxWaiting == 0 && cfg.MaxRunning == 0 && cfg.MaxQueueTimeSeconds == 0) {
			return fmt.Errorf("invalid inference load thresholds for channel %d", id)
		}
		if cfg.MetricsURL == "" && cfg.MetricsPort > 0 && cfg.MetricsPort <= 65535 {
			cfg.MetricsURL = fmt.Sprintf("http://127.0.0.1:%d/metrics", cfg.MetricsPort)
		} else if cfg.MetricsPort != 0 {
			return fmt.Errorf("invalid inference metrics port or conflicting URL for channel %d", id)
		}
		endpoint, err := url.Parse(cfg.MetricsURL)
		if err != nil || (endpoint.Scheme != "http" && endpoint.Scheme != "https") ||
			endpoint.Hostname() == "" || endpoint.EscapedPath() != "/metrics" || endpoint.User != nil ||
			endpoint.RawQuery != "" || endpoint.ForceQuery || endpoint.Fragment != "" {
			return fmt.Errorf("channel %d requires an HTTP(S) /metrics URL without credentials, query, or fragment", id)
		}
		monitors[id] = &inferenceLoadMonitor{config: cfg}
	}
	inferenceLoadMonitors = monitors

	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.Proxy = nil
	client := &http.Client{
		Timeout:   500 * time.Millisecond,
		Transport: transport,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
	slots := make(chan struct{}, 256)
	for _, monitor := range monitors {
		go monitor.poll(ctx, client, slots)
	}
	return nil
}

func (m *inferenceLoadMonitor) poll(ctx context.Context, client *http.Client, slots chan struct{}) {
	delay := time.NewTimer(rand.N(inferenceSampleInterval))
	defer delay.Stop()
	select {
	case <-ctx.Done():
		return
	case <-delay.C:
	}
	ticker := time.NewTicker(inferenceSampleInterval)
	defer ticker.Stop()
	for {
		select {
		case slots <- struct{}{}:
			m.scrape(ctx, client)
			<-slots
		default:
			// Do not accumulate a backlog of stale scrape requests.
		}
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
	}
}

func (m *inferenceLoadMonitor) scrape(ctx context.Context, client *http.Client) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, m.config.MetricsURL, nil)
	if err != nil {
		return
	}
	req.Header.Set("Accept", "text/plain; version=0.0.4")
	resp, err := client.Do(req)
	if err != nil {
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return
	}
	if next, err := readInferenceLoad(resp.Body, m.config.MaxQueueTimeSeconds > 0); err == nil {
		m.update(next, time.Now())
	}
}

func readInferenceLoad(r io.Reader, requireQueueTime bool) (map[string]inferenceLoadSample, error) {
	body, err := io.ReadAll(io.LimitReader(r, inferenceMetricsMaxSize+1))
	if err != nil {
		return nil, err
	}
	if len(body) > inferenceMetricsMaxSize {
		return nil, fmt.Errorf("vLLM metrics response exceeds size limit")
	}
	var parser expfmt.TextParser
	families, err := parser.TextToMetricFamilies(bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	engines := make(map[string]inferenceLoadSample)
	for _, metric := range families["vllm:num_requests_waiting"].GetMetric() {
		key := inferenceMetricKey(metric)
		sample := engines[key]
		gauge := metric.GetGauge()
		sample.waiting = gauge.GetValue()
		sample.hasWaiting = gauge != nil && validInferenceMetric(sample.waiting)
		engines[key] = sample
	}
	for _, metric := range families["vllm:num_requests_running"].GetMetric() {
		key := inferenceMetricKey(metric)
		sample := engines[key]
		gauge := metric.GetGauge()
		sample.running = gauge.GetValue()
		sample.hasRunning = gauge != nil && validInferenceMetric(sample.running)
		engines[key] = sample
	}
	if requireQueueTime {
		for _, metric := range families["vllm:request_queue_time_seconds"].GetMetric() {
			key := inferenceMetricKey(metric)
			sample := engines[key]
			h := metric.GetHistogram()
			sample.queueSum = h.GetSampleSum()
			sample.queueCount = float64(h.GetSampleCount())
			sample.hasQueueTime = h != nil && h.SampleCount != nil && h.SampleSum != nil && validInferenceMetric(sample.queueSum)
			engines[key] = sample
		}
	}
	if len(engines) == 0 {
		return nil, fmt.Errorf("no vLLM inference load metrics")
	}
	return engines, nil
}

func inferenceMetricKey(metric *metrics.Metric) string {
	labels := make([]string, 0, len(metric.Label))
	for _, pair := range metric.Label {
		labels = append(labels, pair.GetName()+"="+strconv.Quote(pair.GetValue()))
	}
	slices.Sort(labels)
	return strings.Join(labels, ",")
}

func validInferenceMetric(value float64) bool {
	return value >= 0 && !math.IsInf(value, 0)
}

func (m *inferenceLoadMonitor) update(engines map[string]inferenceLoadSample, now time.Time) {
	if previous := m.sample.Load(); previous != nil && now.Sub(previous.at) <= inferenceSampleMaxAge {
		for key, next := range engines {
			last := previous.engines[key]
			if !next.hasWaiting || !next.hasQueueTime || !last.hasQueueTime || next.waiting == 0 ||
				next.queueCount < last.queueCount || next.queueSum < last.queueSum {
				continue
			}
			if next.queueCount > last.queueCount {
				next.queueTime = (next.queueSum - last.queueSum) / (next.queueCount - last.queueCount)
				next.queueObservedAt = now
			} else {
				next.queueTime = last.queueTime
				next.queueObservedAt = last.queueObservedAt
			}
			engines[key] = next
		}
	}
	m.sample.Store(&inferenceLoadSnapshot{engines: engines, at: now})
}

func (m *inferenceLoadMonitor) availability(now time.Time) inferenceAvailability {
	snapshot := m.sample.Load()
	if snapshot == nil || now.Sub(snapshot.at) > inferenceSampleMaxAge {
		return inferenceUnknown
	}
	result := inferenceFull
	if len(snapshot.engines) < max(m.config.ExpectedEngines, 1) {
		result = inferenceUnknown
	}
	for _, sample := range snapshot.engines {
		switch sample.availability(m.config, now) {
		case inferenceAvailable:
			return inferenceAvailable
		case inferenceUnknown:
			result = inferenceUnknown
		}
	}
	return result
}

func (s inferenceLoadSample) availability(config inferenceLoadConfig, now time.Time) inferenceAvailability {
	waitingLimit := config.MaxWaiting > 0
	runningLimit := config.MaxRunning > 0
	timeLimit := config.MaxQueueTimeSeconds > 0
	queueTimeKnown := !s.queueObservedAt.IsZero() && now.Sub(s.queueObservedAt) <= inferenceSampleMaxAge
	if waitingLimit && s.hasWaiting && s.waiting >= float64(config.MaxWaiting) ||
		runningLimit && s.hasRunning && s.running >= float64(config.MaxRunning) ||
		timeLimit && s.hasWaiting && s.waiting > 0 && queueTimeKnown && s.queueTime >= config.MaxQueueTimeSeconds {
		return inferenceFull
	}
	if waitingLimit && !s.hasWaiting || runningLimit && !s.hasRunning ||
		timeLimit && (!s.hasWaiting || s.waiting > 0 && !queueTimeKnown) {
		return inferenceUnknown
	}
	return inferenceAvailable
}

func inferenceChannelAvailability(channelID int, now time.Time) inferenceAvailability {
	if monitor := inferenceLoadMonitors[channelID]; monitor != nil {
		return monitor.availability(now)
	}
	return inferenceUnknown
}
