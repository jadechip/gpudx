package job

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/ui"
)

// Anomaly is something that sets one rank apart from the others.
type Anomaly struct {
	Rank     int             `json:"rank"`
	Kind     string          `json:"kind"` // missing | exited | stopped | io (D state) | no-answer | phase | gpu-idle | cpu-idle | wchan | starting
	Priority int             `json:"priority"`
	Severity report.Severity `json:"severity"`
	Text     string          `json:"text"`
	Detail   string          `json:"detail,omitempty"`
	Evidence report.Evidence `json:"evidence"`
}

// Priorities: the strongest reason to call a rank the odd one out first.
const (
	prioTeardown = 110 // a stopped or blocked survivor after the others exited
	prioMissing  = 100
	prioExited   = 90
	prioStopped  = 80
	prioIO       = 60
	prioNoAnswer = 50
	prioPhase    = 45
	prioGPUIdle  = 40
	prioCPUIdle  = 30
	prioWchan    = 10
	prioStarting = 5 // never the odd one out
)

// Anomalies compares the ranks with each other (most important first).
func Anomalies(j *Job) []Anomaly {
	var out []Anomaly
	if j == nil {
		return nil
	}
	// Teardown: some ranks are gone and every survivor is stopped or blocked. The
	// survivor is the culprit: the NCCL watchdog (or torchrun) ended the ranks that
	// waited for it, and nobody is left waiting.
	gone, alive, stuck := len(j.Missing), 0, 0
	for _, r := range j.Ranks {
		switch {
		case r.State == "Z" || r.State == "X":
			gone++
		case r.State == "T" || r.State == "t" || r.Blocked():
			alive++
			stuck++
		default:
			alive++
		}
	}
	teardown := gone > 0 && alive > 0 && stuck == alive
	waiting := ", and the others will wait for it"
	if alive == stuck {
		waiting = ""
	}
	for _, m := range j.Missing {
		who := fmt.Sprintf("local rank %d", m.LocalRank)
		if m.Rank >= 0 {
			who = fmt.Sprintf("rank %d (local %d)", m.Rank, m.LocalRank)
		}
		out = append(out, Anomaly{Rank: m.Rank, Kind: "missing", Priority: prioMissing, Severity: report.Bad,
			Text:     who + " has no process on this node",
			Detail:   fmt.Sprintf("LOCAL_WORLD_SIZE=%d but only %d rank process(es) were found: it crashed or was killed%s", j.LocalWorld, len(j.Ranks), waiting),
			Evidence: report.Evidence{Source: "/proc/*/environ", At: j.At, Measured: fmt.Sprintf("%d of %d local ranks", len(j.Ranks), j.LocalWorld), Expected: fmt.Sprint(j.LocalWorld)}})
	}
	for _, r := range j.Ranks {
		src := fmt.Sprintf("/proc/%d/stat", r.PID)
		switch r.State {
		case "Z", "X":
			out = append(out, Anomaly{Rank: r.Rank, Kind: "exited", Priority: prioExited, Severity: report.Bad,
				Text:     fmt.Sprintf("rank %d (PID %d) has exited (state %s)", r.Rank, r.PID, r.State),
				Evidence: report.Evidence{Source: src, At: j.At, Measured: "state " + r.State, Note: StateMeaning(r.State)}})
		case "T", "t":
			out = append(out, Anomaly{Rank: r.Rank, Kind: "stopped", Priority: prioStopped, Severity: report.Bad,
				Text:     fmt.Sprintf("rank %d (PID %d) is stopped (state %s)", r.Rank, r.PID, r.State),
				Detail:   StateMeaning(r.State) + "; it computes nothing, answers nothing, and never joins the next collective",
				Evidence: report.Evidence{Source: src, At: j.At, Measured: "state " + r.State + waitSuffix(r), Expected: "R or S"}})
		case "D":
			switch {
			case !r.Blocked(): // gone by the end of the CPU sample: a moment in the kernel
			case r.InDriver():
				out = append(out, DriverAnomaly(j, r, r.Young(j.At) && !steppedNow(j)))
			default:
				out = append(out, Anomaly{Rank: r.Rank, Kind: "io", Priority: prioIO, Severity: report.Bad,
					Text:     fmt.Sprintf("rank %d (PID %d) is blocked in the kernel (state D%s)", r.Rank, r.PID, waitSuffix(r)),
					Detail:   StateMeaning("D"),
					Evidence: report.Evidence{Source: src, At: j.At, Measured: "state D" + waitSuffix(r), Expected: "R or S"}})
			}
		}
	}
	// Endpoints: a rank whose endpoint stops answering while the others answer.
	answering, silent := 0, []*Rank{}
	for _, r := range j.Ranks {
		e := r.Endpoint()
		if e == nil || !e.Probed {
			continue
		}
		if e.Answers() {
			answering++
		} else {
			silent = append(silent, r)
		}
	}
	if answering > 0 && len(silent) > 0 {
		for _, r := range silent {
			e := r.Endpoint()
			out = append(out, Anomaly{Rank: r.Rank, Kind: "no-answer", Priority: prioNoAnswer, Severity: report.Bad,
				Text:     fmt.Sprintf("rank %d's endpoint :%d does not answer (the other ranks' do)", r.Rank, e.Port),
				Detail:   "a frozen or blocked process stops serving metrics/heartbeats: that is the evidence an exporter or a health check sees",
				Evidence: report.Evidence{Source: fmt.Sprintf("GET http://127.0.0.1:%d/metrics", e.Port), At: j.At, Measured: e.Probe.Err, Expected: fmt.Sprintf("HTTP 200 within %s", ProbeTimeout)}})
		}
	}
	// Training phase (from the metrics endpoints): one rank in a different phase.
	phases := map[string][]int{}
	nPh := 0
	for _, r := range j.Ranks {
		if e := r.Endpoint(); e != nil && e.Answers() && e.Metrics != nil && e.Metrics.Phase != "" {
			phases[e.Metrics.Phase] = append(phases[e.Metrics.Phase], r.Rank)
			nPh++
		}
	}
	if len(phases) > 1 && nPh >= 3 {
		major, mn := "", 0
		for ph, rs := range phases {
			if len(rs) > mn || (len(rs) == mn && ph < major) {
				major, mn = ph, len(rs)
			}
		}
		if mn*2 > nPh {
			for ph, rs := range phases {
				if ph == major {
					continue
				}
				for _, rk := range rs {
					r := j.Rank(rk)
					e := r.Endpoint()
					out = append(out, Anomaly{Rank: rk, Kind: "phase", Priority: prioPhase, Severity: report.Warn,
						Text:     fmt.Sprintf("rank %d is in phase %q while the others are in %q", rk, ph, major),
						Evidence: report.Evidence{Source: fmt.Sprintf("GET :%d/metrics", e.Port), At: j.At, Measured: "phase " + ph, Expected: "phase " + major + " like the others"}})
				}
			}
		}
	}
	// GPU activity: idle while the others are busy.
	busy, idle := 0, []*Rank{}
	for _, r := range j.Ranks {
		if r.GPU == nil {
			continue
		}
		switch r.GPU.Activity.Activity {
		case insight.Spin, insight.Compute:
			busy++
		case insight.Idle:
			idle = append(idle, r)
		}
	}
	if busy > 0 && len(idle) > 0 && len(idle) < busy+len(idle) {
		for _, r := range idle {
			g := r.GPU
			out = append(out, Anomaly{Rank: r.Rank, Kind: "gpu-idle", Priority: prioGPUIdle, Severity: report.Warn,
				Text:     fmt.Sprintf("rank %d's GPU %d is idle (%.0f%%, %.0f W) while the others' are busy", r.Rank, g.Index, g.UtilPct, g.PowerW),
				Detail:   "no kernels resident: the rank is not in a collective, it is stuck before the GPU (or frozen)",
				Evidence: report.Evidence{Source: "nvidia-smi -q -x", At: j.At, Measured: fmt.Sprintf("%.0f%% util, %.0f W", g.UtilPct, g.PowerW), Note: g.Activity.Reason}})
		}
	}
	// CPU: ranks at ~0% while the others burn CPU (spin-waiting in a sync, NCCL connect
	// retries): the idle ones, when they are no more than half.
	var cpuIdle, cpuBusy []*Rank
	var busyCPU []float64
	for _, r := range j.Ranks {
		switch {
		case math.IsNaN(r.CPU):
		case r.CPU < 5:
			cpuIdle = append(cpuIdle, r)
		case r.CPU >= 50:
			cpuBusy, busyCPU = append(cpuBusy, r), append(busyCPU, r.CPU)
		}
	}
	if len(cpuIdle) > 0 && len(cpuBusy) > 0 && len(cpuIdle) <= len(cpuBusy) {
		med := median(busyCPU)
		var rs []int
		for _, r := range cpuBusy {
			rs = append(rs, r.Rank)
		}
		others := "the others use"
		if len(cpuIdle)+len(cpuBusy) < len(j.Ranks) || len(cpuIdle) > 1 {
			others = rankList(rs) + " use"
		}
		for _, r := range cpuIdle {
			out = append(out, Anomaly{Rank: r.Rank, Kind: "cpu-idle", Priority: prioCPUIdle, Severity: report.Warn,
				Text:     fmt.Sprintf("rank %d uses %.0f%% CPU (state %s) while %s ~%.0f%%", r.Rank, r.CPU, r.State, others, med),
				Evidence: report.Evidence{Source: fmt.Sprintf("/proc/%d/stat (sampled)", r.PID), At: j.At, Measured: fmt.Sprintf("%.0f%% of a core", r.CPU), Expected: fmt.Sprintf("~%.0f%% like %s", med, strings.TrimSuffix(others, " use"))}})
		}
	}
	// Main-thread wait channel: different from everyone else's.
	if len(j.Ranks) >= 3 {
		counts := map[string]int{}
		for _, r := range j.Ranks {
			counts[r.Wchan]++
		}
		for _, r := range j.Ranks {
			if counts[r.Wchan] == 1 && r.State != "T" && r.State != "t" {
				out = append(out, Anomaly{Rank: r.Rank, Kind: "wchan", Priority: prioWchan, Severity: report.Info,
					Text:     fmt.Sprintf("rank %d's main thread waits in %s, unlike the others", r.Rank, wchanText(r.Wchan, r.State)),
					Evidence: report.Evidence{Source: fmt.Sprintf("/proc/%d/wchan", r.PID), At: j.At, Measured: r.Wchan, Note: WchanMeaning(r.Wchan, r.State)}})
			}
		}
	}
	if teardown {
		for i := range out {
			if out[i].Kind == "stopped" || out[i].Kind == "io" {
				out[i].Priority = prioTeardown
				out[i].Detail = strings.TrimPrefix(out[i].Detail+"; ", "; ") + "the other ranks have exited: the NCCL watchdog or torchrun ended the ranks that waited for it"
			}
		}
	}
	sort.SliceStable(out, func(a, b int) bool { return out[a].Priority > out[b].Priority })
	return out
}

// DriverAnomaly is a rank in D state inside the NVIDIA driver. While the job starts up
// it is CUDA initialising the GPU (Kind "starting", never the odd one out); otherwise
// the GPU or the driver is wedged (Kind "io", like any D state, so that live views
// debounce it the same way).
func DriverAnomaly(j *Job, r *Rank, starting bool) Anomaly {
	ev := report.Evidence{Source: fmt.Sprintf("/proc/%d/stat, /proc/%d/wchan", r.PID, r.PID), At: j.At, Measured: "state D" + waitSuffix(r), Expected: "R or S"}
	if starting {
		ev.Note = "normal for a few seconds while CUDA initialises a GPU"
		return Anomaly{Rank: r.Rank, Kind: "starting", Priority: prioStarting, Severity: report.Info,
			Text: fmt.Sprintf("rank %d is starting: CUDA is initialising its GPU (state D inside the NVIDIA driver)", r.Rank), Evidence: ev}
	}
	return Anomaly{Rank: r.Rank, Kind: "io", Priority: prioIO, Severity: report.Bad,
		Text:     fmt.Sprintf("rank %d (PID %d) is stuck inside the NVIDIA driver (state D%s)", r.Rank, r.PID, waitSuffix(r)),
		Detail:   "a process that stays in D state inside the driver means the GPU or the driver is wedged: check gpudx xid / dmesg",
		Evidence: ev}
}

// steppedNow reports whether a rank's metrics endpoint shows a step since the ranks
// started (this attempt).
func steppedNow(j *Job) bool {
	t := j.Started()
	for _, r := range j.Ranks {
		if e := r.Endpoint(); e != nil && e.Answers() && e.Metrics != nil && !math.IsNaN(e.Metrics.LastStepAt) {
			if !t.IsZero() && !time.Unix(0, int64(e.Metrics.LastStepAt*1e9)).Before(t) {
				return true
			}
		}
	}
	return false
}

// OddOneOut is the rank most clearly different from the others, with every reason.
type OddOneOut struct {
	Rank    int       `json:"rank"`
	Missing bool      `json:"missing,omitempty"`
	Reasons []Anomaly `json:"reasons"`
	// Also are other ranks with the same first reason (ranks 1 and 3 idle while 0 and 2
	// spin; several ranks missing).
	Also []int `json:"also,omitempty"`
}

// Odd picks the odd one out (nil when the ranks look alike).
func Odd(anoms []Anomaly) *OddOneOut {
	if len(anoms) == 0 || anoms[0].Priority <= prioWchan {
		return nil
	}
	top := anoms[0]
	o := &OddOneOut{Rank: top.Rank, Missing: top.Kind == "missing"}
	for _, a := range anoms {
		switch {
		case a.Rank == top.Rank:
			o.Reasons = append(o.Reasons, a)
		case a.Kind == top.Kind && a.Priority == top.Priority && !containsInt(o.Also, a.Rank):
			o.Also = append(o.Also, a.Rank)
		}
	}
	sort.Ints(o.Also)
	return o
}

// Ranks is the odd one out and the ranks like it.
func (o *OddOneOut) Ranks() []int {
	rs := append([]int{o.Rank}, o.Also...)
	sort.Ints(rs)
	return rs
}

func containsInt(xs []int, x int) bool {
	for _, v := range xs {
		if v == x {
			return true
		}
	}
	return false
}

// rankList is "rank 2" or "ranks 0,2-3".
func rankList(rs []int) string {
	if len(rs) == 1 {
		return fmt.Sprintf("rank %d", rs[0])
	}
	return "ranks " + ui.Ranks(rs)
}

func median(xs []float64) float64 {
	s := append([]float64(nil), xs...)
	sort.Float64s(s)
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}

func waitSuffix(r *Rank) string {
	if r.Wchan == "" || r.Wchan == "0" {
		return ""
	}
	return ", wchan " + r.Wchan
}

func wchanText(w, state string) string {
	if m := WchanMeaning(w, state); m != "" {
		return fmt.Sprintf("%s (%s)", w, m)
	}
	if w == "" {
		return "nothing (running)"
	}
	return w
}

// StateCell is a short coloured state for tables: "T stopped".
func StateCell(r *Rank) report.Cell {
	switch r.State {
	case "R":
		return report.C(report.None, "R running")
	case "S":
		return report.C(report.None, "S sleeping")
	case "D":
		if r.InDriver() {
			return report.C(report.Warn, "D in driver")
		}
		return report.C(report.Bad, "D I/O wait")
	case "T", "t":
		return report.C(report.Bad, r.State+" stopped")
	case "Z", "X":
		return report.C(report.Bad, r.State+" exited")
	}
	return report.C(report.None, r.State)
}

// ThreadSummary is "52 threads: 2 R, 50 S".
func ThreadSummary(r *Rank) string {
	if r.Threads == 0 {
		return "?"
	}
	s := fmt.Sprintf("%d threads", r.Threads)
	var parts []string
	for _, st := range []string{"R", "S", "D", "T", "t", "Z"} {
		if n := r.ThreadStates[st]; n > 0 {
			parts = append(parts, fmt.Sprintf("%d %s", n, st))
		}
	}
	if len(parts) > 0 {
		s += ": " + strings.Join(parts, ", ")
	}
	return s
}
