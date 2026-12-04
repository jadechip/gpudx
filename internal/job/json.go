package job

import (
	"encoding/json"

	"github.com/jadechip/gpudx/internal/ui"
)

// JSON: gpudx uses NaN for an unknown number (CPU before a sample, a metric the trainer
// does not export, a GPU reading nvidia-smi does not report). encoding/json refuses NaN,
// so these types write null instead.

// MarshalJSON writes unknown CPU use as null.
func (r Rank) MarshalJSON() ([]byte, error) {
	type plain Rank
	return json.Marshal(struct {
		plain
		CPU       *float64 `json:"cpu_pct"`
		GPUMemMiB *float64 `json:"gpu_mem_mib,omitempty"`
		RSSBytes  *float64 `json:"rss_bytes"`
	}{plain(r), ui.Finite(r.CPU), ui.FiniteNonZero(r.GPUMemMiB), ui.Finite(r.RSSBytes)})
}

// MarshalJSON writes unknown readings as null.
func (g GPU) MarshalJSON() ([]byte, error) {
	type plain GPU
	return json.Marshal(struct {
		plain
		UtilPct  *float64 `json:"util_pct"`
		PowerW   *float64 `json:"power_w"`
		LimitW   *float64 `json:"power_limit_w"`
		MemMiB   *float64 `json:"mem_used_mib"`
		MemTotal *float64 `json:"mem_total_mib,omitempty"`
		TempC    *float64 `json:"temp_c,omitempty"`
	}{plain(g), ui.Finite(g.UtilPct), ui.Finite(g.PowerW), ui.Finite(g.LimitW), ui.Finite(g.MemMiB),
		ui.FiniteNonZero(g.MemTotal), ui.FiniteNonZero(g.TempC)})
}

// MarshalJSON writes metrics the trainer does not export as null.
func (m Metrics) MarshalJSON() ([]byte, error) {
	type plain Metrics
	return json.Marshal(struct {
		plain
		LastStep       *float64 `json:"last_step"`
		LastStepAt     *float64 `json:"last_step_timestamp_seconds"`
		CheckpointStep *float64 `json:"checkpoint_step"`
		ResumedFrom    *float64 `json:"resumed_from_step"`
	}{plain(m), ui.Finite(m.LastStep), ui.Finite(m.LastStepAt), ui.Finite(m.CheckpointStep), ui.Finite(m.ResumedFrom)})
}

// MarshalJSON writes unknown memory as nothing.
func (o OtherProc) MarshalJSON() ([]byte, error) {
	type plain OtherProc
	return json.Marshal(struct {
		plain
		MemMiB *float64 `json:"mem_mib,omitempty"`
	}{plain(o), ui.FiniteNonZero(o.MemMiB)})
}
