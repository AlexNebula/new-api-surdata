package service

import (
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestInferenceLoadMetrics(t *testing.T) {
	const metrics = `# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0"} 1
vllm:num_requests_waiting{engine="1"} 2
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0"} 4
vllm:num_requests_running{engine="1"} 5
# TYPE vllm:request_queue_time_seconds histogram
vllm:request_queue_time_seconds_sum{engine="0"} 10
vllm:request_queue_time_seconds_count{engine="0"} 4
vllm:request_queue_time_seconds_sum{engine="1"} 16
vllm:request_queue_time_seconds_count{engine="1"} 8
`
	sample, err := readInferenceLoad(strings.NewReader(metrics), true)
	require.NoError(t, err)
	assert.Equal(t, inferenceLoadSample{waiting: 3, running: 9, queueSum: 26, queueCount: 12}, sample)
	_, err = readInferenceLoad(strings.NewReader(metrics[:strings.Index(metrics, "# TYPE vllm:request_queue_time_seconds")]), true)
	require.ErrorContains(t, err, "missing queue time histogram")
}

func TestInferenceLoadDecisions(t *testing.T) {
	monitor := inferenceLoadMonitor{config: inferenceLoadConfig{MaxWaiting: 4, MaxRunning: 8, MaxQueueTimeSeconds: 2}}
	start := time.Unix(100, 0)
	assert.Empty(t, monitor.overloadReason(start))
	monitor.update(inferenceLoadSample{waiting: 4, running: 7, queueSum: 10, queueCount: 5}, start)
	assert.Equal(t, "inference_waiting_limit", monitor.overloadReason(start))
	now := start.Add(time.Second)
	monitor.update(inferenceLoadSample{waiting: 1, running: 8, queueSum: 13, queueCount: 6}, now)
	assert.Equal(t, "inference_running_limit", monitor.overloadReason(now))
	now = now.Add(time.Second)
	monitor.update(inferenceLoadSample{waiting: 1, running: 5, queueSum: 17, queueCount: 8}, now)
	assert.Equal(t, "inference_queue_time_limit", monitor.overloadReason(now))
	assert.Empty(t, monitor.overloadReason(now.Add(6*time.Second)), "an expired snapshot must fail open")
	now = now.Add(time.Second)
	monitor.update(inferenceLoadSample{running: 5, queueSum: 17, queueCount: 8}, now)
	assert.Empty(t, monitor.overloadReason(now), "a drained queue immediately clears past delay")
	now = now.Add(time.Second)
	monitor.update(inferenceLoadSample{waiting: 1, running: 5, queueSum: 0, queueCount: 0}, now)
	assert.Empty(t, monitor.overloadReason(now), "a backend restart requires a new histogram baseline")
}
