package insight

import (
	"fmt"
	"math"
	"sort"

	"github.com/jadechip/gpudx/internal/ui"
)

// Peers compares GPUs on one node (they usually run ranks of the same job, doing the
// same work in lock-step) and returns the activity findings: the odd one out, everyone
// spinning, a straggler, a power outlier. When nothing looks wrong it returns a single
// summary finding, so callers can always print the first finding as the headline.
func Peers(rs []Reading, vs []Verdict) []Finding {
	if len(rs) == 0 || len(rs) != len(vs) {
		return nil
	}
	var compute, spin, idleJob, idleFree, unknown []int
	for i, v := range vs {
		g := rs[i].GPU
		switch v.Activity {
		case Compute:
			compute = append(compute, g)
		case Spin:
			spin = append(spin, g)
		case Idle:
			if rs[i].Procs != 0 { // holds a process, or unknown (live view without process data)
				idleJob = append(idleJob, g)
			} else {
				idleFree = append(idleFree, g)
			}
		default:
			unknown = append(unknown, g)
		}
	}
	busy := len(compute) + len(spin)
	var out []Finding
	procsHint := "`gpudx procs` to see which rank runs there, then `py-spy dump --pid <pid>` to see where it is stuck"

	// Idle GPUs with a process while peers are busy: the classic culprit.
	idleCulprits := idleJob
	if busy > 0 && len(idleCulprits) == 0 && len(idleFree) > 0 && len(spin) > 0 {
		// Peers are waiting in a collective and a GPU without a visible process is idle:
		// in a container its process may simply be invisible; still the prime suspect.
		idleCulprits = idleFree
	}
	if busy > 0 && len(idleCulprits) > 0 && len(idleCulprits) < len(rs) {
		f := Finding{Code: "odd-one-out", GPUs: idleCulprits, Hint: procsHint}
		peers, s := fmt.Sprintf("%d peers", busy), ""
		if busy == 1 {
			peers, s = "its peer", "s"
		}
		if len(spin) >= len(compute) {
			f.Level = ui.Bad
			f.Title = fmt.Sprintf("%s idle while %s spin%s at 100%% util: likely culprit of a hang", GPUList(idleCulprits), peers, s)
			f.Why = "busy-but-low-power peers are waiting inside a collective; the idle GPU's rank never joined it " +
				"(stuck in data loading, CPU work, I/O or a deadlock). The ranks that time out are only victims."
		} else {
			f.Level = ui.Warn
			f.Title = fmt.Sprintf("%s idle while %s compute%s: straggler or unused GPU", GPUList(idleCulprits), peers, s)
			f.Why = "in a data-parallel job every GPU does the same work; an idle one is starved (data loader, CPU) or not part of the job"
		}
		out = append(out, f)
	}

	switch {
	case len(spin) > 0 && len(compute) == 0 && len(idleCulprits) == 0:
		out = append(out, Finding{Level: ui.Warn, Code: "all-spin", GPUs: spin,
			Title: fmt.Sprintf("%s at high util but low power: spinning, not computing", GPUList(spin)),
			Why: "busy at low power is a kernel that waits: in a multi-GPU job, a collective whose missing rank is on " +
				"another node, or slow communication (NCCL fallback to sockets?); in a single-GPU job, a kernel that never finishes",
			Hint: "`gpudx fr <dumps>` or `gpudx logs timeline` to find the rank that never joined; `gpudx nvlink --watch` to see if data moves"})
	case len(spin) > 0 && len(compute) > 0 && len(compute) < len(spin):
		out = append(out, Finding{Level: ui.Warn, Code: "straggler", GPUs: compute,
			Title: fmt.Sprintf("%s still computing while %s spin waiting: straggler", GPUList(compute), GPUList(spin)),
			Why:   "ranks that finish a step early wait inside the next collective at 100% util and low power; the one still computing holds everyone up",
			Hint:  procsHint})
	case len(spin) > 0 && len(compute) > 0:
		out = append(out, Finding{Level: ui.Warn, Code: "spinning", GPUs: spin,
			Title: fmt.Sprintf("%s spinning while %s compute", GPUList(spin), GPUList(compute)),
			Why:   "it waits in a collective its peers have not reached; fine if brief, a mismatch or slow link if it persists",
			Hint:  "watch it with `gpudx top`"})
	}

	// Power outliers among computing GPUs: same job, less work done.
	if len(compute) >= 2 {
		frac := map[int]float64{}
		for _, r := range rs {
			frac[r.GPU] = r.PowerFrac()
		}
		var low []int
		var detail []string
		for _, g := range compute {
			var others []float64
			for _, o := range compute {
				if o != g && !math.IsNaN(frac[o]) {
					others = append(others, frac[o])
				}
			}
			med := median(others)
			if !math.IsNaN(frac[g]) && med > 0.5 && frac[g] < 0.65*med {
				low = append(low, g)
				detail = append(detail, fmt.Sprintf("GPU %d at %s of its limit vs ~%s on peers", g, ui.Pct(frac[g]*100), ui.Pct(med*100)))
			}
		}
		if len(low) > 0 && len(low) < len(compute) {
			out = append(out, Finding{Level: ui.Warn, Code: "power-outlier", GPUs: low,
				Title: fmt.Sprintf("%s drawing much less power than its peers", GPUList(low)),
				Why:   joinDetails(detail) + ": same job, less work done (throttled, power-capped, starved for data or on a slower path)",
				Hint:  "`gpudx status --wide` shows clock reasons; `gpudx top` to see if it persists"})
		}
	}

	if len(out) > 0 {
		return out
	}
	// Nothing wrong with activity: one summary line.
	n := len(rs)
	switch {
	case len(compute) == n:
		return []Finding{{Level: ui.Good, Code: "all-compute", GPUs: compute,
			Title: fmt.Sprintf("%s computing%s", allOf(n), rangeSummary(rs, compute))}}
	case len(idleJob) == n:
		return []Finding{{Level: ui.Warn, Code: "all-idle-job", GPUs: idleJob,
			Title: fmt.Sprintf("%s idle but held by processes: the job is not launching GPU work", allOf(n)),
			Why:   "starting up, checkpointing, data loading, evaluating on CPU, or blocked on a CPU-side barrier/TCPStore",
			Hint:  "`gpudx procs`, then `py-spy dump --pid <pid>` on a rank"}}
	case len(idleFree) == n:
		return []Finding{{Level: ui.Info, Code: "all-idle", Title: fmt.Sprintf("%s idle, no processes: nothing is running", allOf(n))}}
	case len(unknown) == n:
		return []Finding{{Level: ui.Info, Code: "unknown", Title: fmt.Sprintf("%s: utilization not reported (MIG or vGPU?)", allOf(n))}}
	}
	f := Finding{Level: ui.Info, Code: "mixed"}
	var parts []string
	if len(compute) > 0 {
		parts = append(parts, fmt.Sprintf("%s computing%s", GPUList(compute), rangeSummary(rs, compute)))
	}
	if len(idleFree) > 0 {
		parts = append(parts, fmt.Sprintf("%s idle with no process (not in use)", GPUList(idleFree)))
	}
	if len(idleJob) > 0 {
		parts = append(parts, fmt.Sprintf("%s idle", GPUList(idleJob)))
	}
	if len(unknown) > 0 {
		parts = append(parts, fmt.Sprintf("%s unknown", GPUList(unknown)))
	}
	f.Title = joinDetails(parts)
	return []Finding{f}
}

func allOf(n int) string {
	if n == 1 {
		return "the GPU is"
	}
	if n == 2 {
		return "both GPUs"
	}
	return fmt.Sprintf("all %d GPUs", n)
}

// rangeSummary: " (100% util, 333-389 W of 400 W)".
func rangeSummary(rs []Reading, gpus []int) string {
	in := map[int]bool{}
	for _, g := range gpus {
		in[g] = true
	}
	uLo, uHi, pLo, pHi, lim := math.Inf(1), math.Inf(-1), math.Inf(1), math.Inf(-1), math.NaN()
	sameLimit := true
	for _, r := range rs {
		if !in[r.GPU] {
			continue
		}
		uLo, uHi = math.Min(uLo, r.Util), math.Max(uHi, r.Util)
		if !math.IsNaN(r.PowerW) {
			pLo, pHi = math.Min(pLo, r.PowerW), math.Max(pHi, r.PowerW)
		}
		if !math.IsNaN(r.PowerLimit) {
			if !math.IsNaN(lim) && lim != r.PowerLimit {
				sameLimit = false
			}
			lim = r.PowerLimit
		}
	}
	if math.IsInf(uLo, 0) {
		return ""
	}
	u := ui.Pct(uLo)
	if math.Round(uLo) != math.Round(uHi) {
		u = fmt.Sprintf("%.0f-%s", uLo, ui.Pct(uHi))
	}
	s := " (" + u + " util"
	if !math.IsInf(pLo, 0) {
		p := fmt.Sprintf("%.0f", pLo)
		if math.Round(pLo) != math.Round(pHi) {
			p += fmt.Sprintf("-%.0f", pHi)
		}
		s += ", " + p + " W"
		if !math.IsNaN(lim) && sameLimit {
			s += fmt.Sprintf(" of %.0f W", lim)
		}
	}
	return s + ")"
}

func median(xs []float64) float64 {
	if len(xs) == 0 {
		return math.NaN()
	}
	s := append([]float64(nil), xs...)
	sort.Float64s(s)
	if len(s)%2 == 1 {
		return s[len(s)/2]
	}
	return (s[len(s)/2-1] + s[len(s)/2]) / 2
}

func joinDetails(parts []string) string {
	switch len(parts) {
	case 0:
		return ""
	case 1:
		return parts[0]
	}
	out := parts[0]
	for _, p := range parts[1:] {
		out += "; " + p
	}
	return out
}
