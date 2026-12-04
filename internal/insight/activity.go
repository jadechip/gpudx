// Package insight holds the heuristics gpudx commands share: what a GPU is actually
// doing (idle / spinning / computing), which GPU is the odd one out, and which hardware
// states deserve a look. It turns smi data into plain-words Findings.
//
// The key fact it encodes: nvidia-smi "utilization" only means "a kernel was resident".
// A rank spinning inside a stuck NCCL all-reduce shows 100% util too, but at a fraction
// of the power real compute draws. Measured on 2x A100-SXM4-80GB (limit 400 W):
// training 100% util at ~325-360 W, NCCL-spin victim 100% util at ~89 W, idle 0% at
// ~66 W.
package insight

import (
	"encoding/json"
	"fmt"
	"math"

	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

// Activity is what a GPU appears to be doing.
type Activity string

const (
	Idle    Activity = "idle"    // no kernels resident
	Spin    Activity = "spin?"   // busy but not computing: likely waiting in a collective
	Compute Activity = "compute" // kernels resident and drawing real power
	Unknown Activity = "unknown" // not enough data (MIG, vGPU, N/A fields)
)

// Thresholds used by Classify. Exported so they can be tuned or shown in help text.
var (
	IdleUtilMax   = 5.0  // util (%) below this counts as idle
	SpinUtilMin   = 90.0 // util (%) at or above this can be a spin...
	SpinPowerFrac = 0.35 // ...when power is below this fraction of the limit
)

// Reading is the minimum Classify needs. Use NaN for unknown numbers and -1 for an
// unknown process count.
type Reading struct {
	GPU        int     `json:"gpu"`
	Util       float64 `json:"util_pct"`
	PowerW     float64 `json:"power_w"`
	PowerLimit float64 `json:"power_limit_w"`
	Procs      int     `json:"procs"`
}

// ReadingOf builds a Reading from a -q -x snapshot.
func ReadingOf(g smi.GPU) Reading {
	lim := g.Power.Limit
	if !lim.OK() {
		lim = g.Power.DefaultLimit
	}
	return Reading{GPU: g.Index, Util: g.Util.GPU.F(), PowerW: g.Power.Draw.F(), PowerLimit: lim.F(), Procs: len(g.Processes)}
}

// ReadingOfSample builds a Reading from a fast --query-gpu sample (procs = -1 if unknown).
func ReadingOfSample(s smi.Sample, procs int) Reading {
	return Reading{GPU: s.Index, Util: s.Util.F(), PowerW: s.PowerW.F(), PowerLimit: s.PowerLimitW.F(), Procs: procs}
}

// PowerFrac is power / limit (NaN when unknown).
func (r Reading) PowerFrac() float64 {
	if math.IsNaN(r.PowerW) || math.IsNaN(r.PowerLimit) || r.PowerLimit <= 0 {
		return math.NaN()
	}
	return r.PowerW / r.PowerLimit
}

// Verdict is Classify's answer: an activity, how to colour it, and why, in one line.
type Verdict struct {
	Activity Activity `json:"activity"`
	Level    ui.Level `json:"-"`
	Reason   string   `json:"reason"`
}

// MarshalJSON adds the level as a word.
func (v Verdict) MarshalJSON() ([]byte, error) {
	type plain Verdict
	return json.Marshal(struct {
		plain
		Level string `json:"level"`
	}{plain(v), v.Level.String()})
}

// Classify decides what one GPU is doing from utilization, power and processes.
func Classify(r Reading) Verdict {
	u, frac := r.Util, r.PowerFrac()
	switch {
	case math.IsNaN(u):
		return Verdict{Unknown, ui.Unknown, "utilization not reported (MIG or vGPU?)"}
	case u < IdleUtilMax && r.Procs > 0:
		return Verdict{Idle, ui.Warn, fmt.Sprintf("%s util while %s holds it: stalled (data loading, CPU work, or not yet in the collective)",
			ui.Pct(u), plural(r.Procs, "a process", "%d processes"))}
	case u < IdleUtilMax && r.Procs == 0:
		return Verdict{Idle, ui.Unknown, "no kernels and no processes"}
	case u < IdleUtilMax:
		return Verdict{Idle, ui.Info, fmt.Sprintf("%s util", ui.Pct(u))}
	case u >= SpinUtilMin && frac < SpinPowerFrac:
		return Verdict{Spin, ui.Warn, fmt.Sprintf("%s util but only %.0f W of %.0f W (%s): kernels resident, not computing; typical of a rank waiting in an NCCL collective",
			ui.Pct(u), r.PowerW, r.PowerLimit, ui.Pct(frac*100))}
	case math.IsNaN(frac):
		return Verdict{Compute, ui.Info, fmt.Sprintf("%s util (power not reported, so compute and spinning look the same)", ui.Pct(u))}
	}
	return Verdict{Compute, ui.Good, fmt.Sprintf("%s util at %.0f W (%s of the power limit)", ui.Pct(u), r.PowerW, ui.Pct(frac*100))}
}

func plural(n int, one, many string) string {
	if n == 1 {
		return one
	}
	return fmt.Sprintf(many, n)
}

// GPUList formats GPU indexes for a sentence: "GPU 5", "GPUs 0-3,6".
func GPUList(gpus []int) string {
	if len(gpus) == 1 {
		return fmt.Sprintf("GPU %d", gpus[0])
	}
	return "GPUs " + ui.Ranks(gpus)
}
