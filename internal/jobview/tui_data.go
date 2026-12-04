package jobview

import (
	"context"
	"math"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
	"github.com/jadechip/gpudx/internal/viz"
)

// What the terminal app needs beyond one job's frame: every GPU's recent history, every
// job on the node, every event since gpudx started, and the topology. The watcher keeps
// them on every refresh, whatever the job state (none yet, several, ended).

// maxEvents is how many events the watcher keeps (View.AllEvents); View.Events stays the
// most recent 200, as the snapshot and --watch paths always had.
const maxEvents = 1000

// histSpan is how far back the GPU history goes.
const histSpan = 10 * time.Minute

// GPUSeries is one GPU's recent readings, oldest first, one sample per refresh (NaN and
// StateUnknown where a refresh was missed or the value was not reported).
type GPUSeries struct {
	Power  []float64   `json:"power_w"`
	Util   []float64   `json:"util_pct"`
	Mem    []float64   `json:"mem_used_mib"`
	States []viz.State `json:"states"` // what it did: compute, spin, idle, stopped (its rank), free
}

// ring is a fixed-size history of one GPU.
type ring struct {
	power, util, mem []float64
	state            []viz.State
	head, n          int
	dHeld            bool // the rank on it was in D state (Blocked) on the last refresh
}

func newRing(size int) *ring {
	return &ring{power: make([]float64, size), util: make([]float64, size), mem: make([]float64, size), state: make([]viz.State, size)}
}

func (r *ring) add(p, u, m float64, st viz.State) {
	size := len(r.power)
	i := (r.head + r.n) % size
	if r.n == size {
		i = r.head
		r.head = (r.head + 1) % size
	} else {
		r.n++
	}
	r.power[i], r.util[i], r.mem[i], r.state[i] = p, u, m, st
}

// last returns the newest k samples of util and power (for smoothing).
func (r *ring) last(k int) (util, power []float64) {
	size := len(r.power)
	for j := max(0, r.n-k); j < r.n; j++ {
		i := (r.head + j) % size
		util, power = append(util, r.util[i]), append(power, r.power[i])
	}
	return util, power
}

func (r *ring) series() GPUSeries {
	s := GPUSeries{Power: make([]float64, r.n), Util: make([]float64, r.n), Mem: make([]float64, r.n), States: make([]viz.State, r.n)}
	size := len(r.power)
	for k := 0; k < r.n; k++ {
		i := (r.head + k) % size
		s.Power[k], s.Util[k], s.Mem[k], s.States[k] = r.power[i], r.util[i], r.mem[i], r.state[i]
	}
	return s
}

// nodeHist is the history of every GPU on the node.
type nodeHist struct {
	size int
	gpus map[int]*ring
	slot time.Time // the time slot of the last sample (a multiple of the interval)
}

func newNodeHist(every time.Duration) *nodeHist {
	size := 300
	if every > 0 {
		size = int(histSpan / every)
	}
	return &nodeHist{size: min(3600, max(30, size)), gpus: map[int]*ring{}}
}

// record adds one sample per GPU of the scan. Samples sit on a clock of interval-wide
// slots: a refresh that comes late skips the slots it missed (NaN, StateUnknown), so the
// heatmap's time axis stays true even when refreshes take 1.5× the interval; a long gap
// (a suspended laptop) restarts the clock.
// starting says whether a job is starting up (D state inside the driver is CUDA init then).
func (h *nodeHist) record(scan *job.Scan, now time.Time, every time.Duration, starting func(*job.Job) bool) {
	missed := 0
	switch {
	case h.slot.IsZero() || every <= 0:
		h.slot = now
	default:
		n := max(1, int(math.Round(float64(now.Sub(h.slot))/float64(every))))
		missed = min(h.size, n-1)
		h.slot = h.slot.Add(time.Duration(n) * every)
		if d := now.Sub(h.slot); d > every || d < -every {
			h.slot = now
		}
	}
	if scan.GPUTimeout > 0 { // nvidia-smi did not answer: a gap for every GPU we know, not old numbers
		for _, r := range h.gpus {
			for i := 0; i <= missed; i++ {
				r.add(math.NaN(), math.NaN(), math.NaN(), viz.StateUnknown)
			}
		}
		return
	}
	on, jobOf := ranksOnGPUs(scan)
	for _, g := range scan.GPUs {
		r := h.gpus[g.Index]
		if r == nil {
			r = newRing(h.size)
			h.gpus[g.Index] = r
		} else {
			for i := 0; i < missed; i++ {
				r.add(math.NaN(), math.NaN(), math.NaN(), viz.StateUnknown)
			}
		}
		util, power := r.last(2)
		util, power = append(util, g.UtilPct), append(power, g.PowerW)
		// D state paints a GPU "stopped" only once it held for two refreshes (Blocked at
		// both ends of the CPU sample when there is one) and not while the job starts: a
		// moment in the kernel, or CUDA init, is no freeze.
		rk := on[g.Index]
		held := rk != nil && rk.Blocked()
		countD := held && r.dHeld && (starting == nil || !starting(jobOf[g.Index]))
		r.dHeld = held
		r.add(g.PowerW, g.UtilPct, g.MemMiB, gpuState(g, rk, util, power, countD))
	}
}

// ranksOnGPUs maps a GPU index to the rank process that uses it, and its job (any job
// of the scan).
func ranksOnGPUs(scan *job.Scan) (map[int]*job.Rank, map[int]*job.Job) {
	out, jobs := map[int]*job.Rank{}, map[int]*job.Job{}
	if scan == nil {
		return out, jobs
	}
	for _, j := range scan.Jobs {
		for _, r := range j.Ranks {
			if r.GPU != nil && out[r.GPU.Index] == nil {
				out[r.GPU.Index], jobs[r.GPU.Index] = r, j
			}
		}
	}
	return out, jobs
}

// gpuState is what a GPU does: its rank's process state first (a stopped or exited rank
// is the story, whatever the GPU reads; a D state only when countD: it held), then its
// activity on the mean of the last three readings, as the ACTIVITY column classifies it.
func gpuState(g job.GPU, r *job.Rank, util, power []float64, countD bool) viz.State {
	if r != nil {
		switch {
		case r.State == "T" || r.State == "t" || (r.State == "D" && countD):
			return viz.StateStopped
		case r.State == "Z" || r.State == "X":
			return viz.StateExited
		}
	}
	procs := g.Procs
	if r != nil {
		procs = max(procs, 1)
	}
	if procs == 0 {
		return viz.StateFree
	}
	rd := insight.Reading{GPU: g.Index, Util: meanLast(util, 3), PowerW: meanLast(power, 3), PowerLimit: g.LimitW, Procs: procs}
	switch insight.Classify(rd).Activity {
	case insight.Compute:
		return viz.StateCompute
	case insight.Spin:
		return viz.StateSpin
	case insight.Idle:
		return viz.StateIdle
	}
	return viz.StateUnknown
}

func (h *nodeHist) snapshot() map[int]GPUSeries {
	out := make(map[int]GPUSeries, len(h.gpus))
	for i, r := range h.gpus {
		out[i] = r.series()
	}
	return out
}

// JobSummary is one job on the node, as the Jobs view lists it.
type JobSummary struct {
	N        int           `json:"n"` // position in the list: gpudx job N
	ID       int           `json:"id"`
	Launcher string        `json:"launcher"`
	Ranks    int           `json:"ranks"`   // rank processes here
	World    int           `json:"world"`   // ranks in the whole job (-1 unknown)
	Missing  int           `json:"missing"` // expected here but gone
	GPUs     []int         `json:"gpus"`
	States   string        `json:"states"` // "1 stopped · 3 running"
	Level    ui.Level      `json:"-"`      // the worst of them
	Rate     float64       `json:"steps_per_sec,omitempty"`
	Step     int           `json:"last_step"` // -1 unknown
	Up       time.Duration `json:"uptime_ns"`
	Watched  bool          `json:"watched"`              // the job the Job view shows
	Stuck    string        `json:"stuck,omitempty"`      // watched job only: the header's verdict
	Rdzv     string        `json:"rendezvous,omitempty"` // what tells two runs apart: ":29500" (MASTER_PORT) or "run abc"
	Log      string        `json:"log,omitempty"`        // its log file's name
}

// summarize lists every job of the scan, with the watched one's live verdict.
func (w *watcher) summarize(scan *job.Scan, v *View) []JobSummary {
	var out []JobSummary
	alive := map[string]bool{}
	for i, j := range scan.Jobs {
		alive[jobKey(j)] = true
		s := JobSummary{N: i + 1, ID: j.ID, Launcher: cleanText(j.Launcher), Ranks: len(j.Ranks), World: j.World, Missing: len(j.Missing), Step: -1}
		var gpus []int
		count := map[string]int{}
		for _, r := range j.Ranks {
			if r.GPU != nil {
				gpus = append(gpus, r.GPU.Index)
			}
			count[stateClass(r.State)]++
		}
		s.GPUs = uniqInts(gpus)
		s.States, s.Level = statesText(count, len(j.Missing))
		s.Up = uptime(j, scan.At)
		s.Step, s.Rate = w.jobRate(j)
		s.Rdzv, s.Log = rdzvOf(j), logName(j)
		if v.Job != nil && v.Ended == "" && jobKey(v.Job) == jobKey(j) {
			s.Watched = true
			if v.Rep != nil {
				s.Stuck = v.Verdict
				if p := v.Rep.Progress; p != nil && p.LastStep >= 0 {
					s.Step = p.LastStep
				}
			}
			if v.Rate > 0 {
				s.Rate = v.Rate
			}
		}
		out = append(out, s)
	}
	for id := range w.jobSteps {
		if !alive[id] {
			delete(w.jobSteps, id)
		}
	}
	if j := v.Job; v.Restarting != "" && j != nil && !alive[jobKey(j)] { // between two attempts: still the job
		out = append(out, JobSummary{ID: j.ID, Launcher: j.Launcher, World: j.World, Step: -1, States: "restarting", Level: ui.Info,
			Up: uptime(j, scan.At), Watched: true, Stuck: "restarting", Rdzv: rdzvOf(j), Log: logName(j)})
	}
	return out
}

// rdzvOf is what tells two runs on one node apart: torchrun's run ID when it has one,
// else the rendezvous port.
func rdzvOf(j *job.Job) string {
	if id := j.RunID; id != "" && id != "none" {
		if len(id) > 8 {
			id = id[:8] // a UUID's first group tells runs apart
		}
		return "run " + id
	}
	for _, r := range j.Ranks {
		if p := r.Env["MASTER_PORT"]; p != "" {
			return ":" + p
		}
	}
	return ""
}

func logName(j *job.Job) string {
	if len(j.Logs) == 0 {
		return ""
	}
	return filepath.Base(j.Logs[0])
}

// statesText is "1 stopped · 3 running" (the worrying ones first) and its colour.
func statesText(count map[string]int, missing int) (string, ui.Level) {
	var parts []string
	lvl := ui.Good
	for _, k := range []string{"exited", "stopped", "blocked on I/O", "unknown", "running"} {
		if n := count[k]; n > 0 {
			parts = append(parts, itoa(n)+" "+k)
			switch k {
			case "exited", "stopped":
				lvl = ui.Bad
			case "blocked on I/O":
				lvl = ui.Worst(lvl, ui.Warn)
			}
		}
	}
	if missing > 0 {
		parts = append([]string{itoa(missing) + " missing"}, parts...)
		lvl = ui.Bad
	}
	if len(parts) == 0 {
		return "no process", ui.Warn
	}
	return strings.Join(parts, " · "), lvl
}

// jobRate follows the highest step the job's metrics endpoints report, for jobs the Job
// view is not watching (the watched one has the log too).
func (w *watcher) jobRate(j *job.Job) (int, float64) {
	step, at := -1, time.Time{}
	for _, r := range j.Ranks {
		e := r.Endpoint()
		if e == nil || !e.Answers() || e.Metrics == nil || math.IsNaN(e.Metrics.LastStep) {
			continue
		}
		if s := int(e.Metrics.LastStep); s > step {
			step = s
			if ts := e.Metrics.LastStepAt; !math.IsNaN(ts) && ts > 0 {
				at = time.Unix(0, int64(ts*1e9))
			} else {
				at = j.At
			}
		}
	}
	if step < 0 {
		return -1, 0
	}
	marks := w.jobSteps[jobKey(j)]
	if n := len(marks); n == 0 || marks[n-1].step != step {
		if n > 0 && step < marks[n-1].step {
			marks = nil // restarted from a checkpoint
		}
		marks = append(marks, stepMark{at: at, step: step})
	}
	for len(marks) > 2 && at.Sub(marks[0].at) > 2*time.Minute {
		marks = marks[1:]
	}
	w.jobSteps[jobKey(j)] = marks
	if r := recentRate(marks); r > 0 {
		return step, r
	}
	if n := len(marks); n == 2 { // too few marks to see a stall in
		a, b := marks[0], marks[n-1]
		if d := b.at.Sub(a.at).Seconds(); d > 0 {
			return step, float64(b.step-a.step) / d
		}
	}
	return step, 0
}

// decorate adds what the terminal app shows on every refresh, whatever the job state.
func (w *watcher) decorate(v *View, scan *job.Scan) *View {
	v.NodeScan = scan
	v.GPUHist = w.node.snapshot()
	v.Jobs = w.summarize(scan, v)
	v.AllEvents = append([]Event(nil), w.events...)
	v.EventsTotal = w.total
	if n := len(v.AllEvents); n > 200 {
		v.Events = append([]Event(nil), v.AllEvents[n-200:]...)
	} else {
		v.Events = append([]Event(nil), v.AllEvents...)
	}
	return v
}

// choose makes the watcher follow job id from the next refresh on (Enter in the Jobs
// view). It counts as named: when that job ends, the view says so instead of moving on.
func (w *watcher) choose(id int) { w.wantID = id } // resolved on the next refresh (tickJob)

// jobKey is a job's identity: its Key, or its ID for a job without one.
func jobKey(j *job.Job) string {
	if j.Key != "" {
		return j.Key
	}
	return "pid " + strconv.Itoa(j.ID)
}

// pinJob is the watched job's identity ("" when none).
func (w *watcher) pinJob() string {
	switch {
	case w.pinKey != "":
		return w.pinKey
	case w.pin != 0:
		return "pid " + strconv.Itoa(w.pin)
	}
	return ""
}

// topology reads `nvidia-smi topo -m` until it succeeds once (it does not change while
// gpudx runs). A failure is not kept: t asks again. The call is bounded, so a wedged
// driver can't leave the view "reading…" forever.
func (w *watcher) topology(ctx context.Context) (*smi.Topology, error) {
	w.topoMu.Lock()
	t := w.topo
	w.topoMu.Unlock()
	if t != nil {
		return t, nil
	}
	ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	t, err := smi.Topo(ctx)
	if err != nil {
		return nil, err
	}
	w.topoMu.Lock()
	w.topo = t
	w.topoMu.Unlock()
	return t, nil
}

type topoCache struct {
	topoMu sync.Mutex
	topo   *smi.Topology
}

func itoa(n int) string {
	return strings.TrimSpace(commas(n))
}
