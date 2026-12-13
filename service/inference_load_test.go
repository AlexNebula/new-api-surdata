package service

import (
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/constant"
	"github.com/QuantumNous/new-api/model"
	"github.com/gin-gonic/gin"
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
	engines, err := readInferenceLoad(strings.NewReader(metrics), true)
	require.NoError(t, err)
	require.Len(t, engines, 2)
	sample := engines["engine=\"1\""]
	assert.Equal(t, inferenceLoadSample{waiting: 2, running: 5, queueSum: 16, queueCount: 8, hasWaiting: true, hasRunning: true, hasQueueTime: true}, sample)
}

func TestInferenceLoadDecisions(t *testing.T) {
	monitor := inferenceLoadMonitor{config: inferenceLoadConfig{MaxWaiting: 4, MaxRunning: 8, MaxQueueTimeSeconds: 2, ExpectedEngines: 2}}
	start := time.Unix(100, 0)
	assert.Equal(t, inferenceUnknown, monitor.availability(start))
	full := inferenceLoadSample{waiting: 4, running: 7, hasWaiting: true, hasRunning: true}
	clear := inferenceLoadSample{running: 3, hasWaiting: true, hasRunning: true}
	monitor.update(map[string]inferenceLoadSample{"a": full, "b": clear}, start)
	assert.Equal(t, inferenceAvailable, monitor.availability(start), "a free DP engine keeps its endpoint available")

	now := start.Add(time.Second)
	monitor.update(map[string]inferenceLoadSample{"a": full}, now)
	assert.Equal(t, inferenceUnknown, monitor.availability(now), "missing DP engine must not close the endpoint")
	now = now.Add(time.Second)
	delayed := inferenceLoadSample{waiting: 1, running: 5, queueSum: 10, queueCount: 5, hasWaiting: true, hasRunning: true, hasQueueTime: true}
	monitor.update(map[string]inferenceLoadSample{"a": full, "b": delayed}, now)
	assert.Equal(t, inferenceUnknown, monitor.availability(now), "queue-time histogram needs a baseline")
	now = now.Add(time.Second)
	delayed.queueSum, delayed.queueCount = 13, 6
	monitor.update(map[string]inferenceLoadSample{"a": full, "b": delayed}, now)
	assert.Equal(t, inferenceFull, monitor.availability(now))
	assert.Equal(t, inferenceUnknown, monitor.availability(now.Add(6*time.Second)), "an expired snapshot must fail open")
	now = now.Add(time.Second)
	monitor.update(map[string]inferenceLoadSample{"a": full, "b": clear}, now)
	assert.Equal(t, inferenceAvailable, monitor.availability(now), "a drained queue immediately clears past delay")
}

func TestInferenceLoadRouting(t *testing.T) {
	for _, storage := range []string{"cache", "database"} {
		t.Run(storage, func(t *testing.T) {
			db := setupChannelSelectAutoGroupsTest(t)
			const name = "replicated-model"
			createChannelSelectAutoGroupsChannel(t, db, 3101, "default", name)
			createChannelSelectAutoGroupsChannel(t, db, 3102, "default", name)
			createChannelSelectAutoGroupsChannel(t, db, 3103, "vip", name)
			createChannelSelectAutoGroupsChannel(t, db, 3104, "default", "different-model")
			require.NoError(t, db.Model(&model.Channel{}).Where("id = ?", 3101).Update("priority", 10).Error)
			require.NoError(t, db.Model(&model.Ability{}).Where("channel_id = ?", 3101).Update("priority", 10).Error)
			common.MemoryCacheEnabled = storage == "cache"
			model.InitChannelCache()

			previous := inferenceLoadMonitors
			inferenceLoadMonitors = make(map[int]*inferenceLoadMonitor)
			t.Cleanup(func() { inferenceLoadMonitors = previous })
			setWaiting := func(id int, waiting float64) {
				m := &inferenceLoadMonitor{config: inferenceLoadConfig{MaxWaiting: 4}}
				m.update(map[string]inferenceLoadSample{"": {waiting: waiting, hasWaiting: true}}, time.Now())
				inferenceLoadMonitors[id] = m
			}
			selectModel := func(group string) (*model.Channel, string, *ChannelSelectError) {
				c, _ := gin.CreateTestContext(httptest.NewRecorder())
				common.SetContextKey(c, constant.ContextKeyUserGroup, "default")
				common.SetContextKey(c, constant.ContextKeyTokenAutoGroups, []string{"default", "vip"})
				return SelectChannelForRequest(c, name, &RetryParam{Ctx: c, TokenGroup: group, ModelName: name})
			}

			setWaiting(3101, 4)
			setWaiting(3102, 0)
			setWaiting(3103, 0)
			setWaiting(3104, 0)
			selected, group, problem := selectModel("default")
			require.Nil(t, problem)
			require.NotNil(t, selected)
			assert.Equal(t, 3102, selected.Id, "a lower-priority ready replica handles the request")
			assert.Equal(t, "default", group)

			setWaiting(3102, 4)
			selected, _, problem = selectModel("default")
			assert.Nil(t, selected)
			require.NotNil(t, problem)
			assert.Equal(t, InferenceOverloadCode, problem.Code, "other models and unauthorized groups cannot accept the request")

			selected, group, problem = selectModel("auto")
			require.Nil(t, problem)
			require.NotNil(t, selected)
			assert.Equal(t, 3103, selected.Id)
			assert.Equal(t, "vip", group)

			delete(inferenceLoadMonitors, 3102)
			selected, _, problem = selectModel("auto")
			require.Nil(t, problem)
			require.NotNil(t, selected)
			assert.Equal(t, 3103, selected.Id, "a ready replica is preferred to one with unknown metrics")

			setWaiting(3103, 4)
			selected, _, problem = selectModel("auto")
			require.Nil(t, problem)
			require.NotNil(t, selected)
			assert.Equal(t, 3102, selected.Id, "an unknown replica prevents a fleet-overload response")

			setWaiting(3102, 4)
			selected, _, problem = selectModel("auto")
			assert.Nil(t, selected)
			require.NotNil(t, problem)
			assert.Equal(t, InferenceOverloadCode, problem.Code)
		})
	}
}
