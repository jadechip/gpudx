package jobview

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/jadechip/gpudx/internal/hang"
	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/testfx"
	"github.com/jadechip/gpudx/internal/ui"
	"github.com/jadechip/gpudx/internal/viz"
)

// Round 2 of the field test (numbers in its report).

// N3: start-up D state (CUDA init) is no freeze in the GPU history.
func TestHistoryDoesNotPaintStartupDAsStopped(t *testing.T) {
	at := time.Date(2026, 11, 20, 12, 0, 0, 0, time.UTC)
	scan := func(state string) *job.Scan {
		g := job.GPU{Index: 0, PowerW: 42, UtilPct: 0, LimitW: 250, Procs: 1}
		r := &job.Rank{Proc: job.Proc{PID: 10, State: state}, GPU: &g}
		return &job.Scan{GPUs: []job.GPU{g}, Jobs: []*job.Job{{ID: 1, Ranks: []*job.Rank{r}}}}
	}
	for _, c := range []struct {
		name     string
		states   []string
		starting bool
		want     viz.State
	}{
		{"D once", []string{"R", "D"}, false, viz.StateIdle},
		{"D twice, running job", []string{"D", "D"}, false, viz.StateStopped},
		{"D twice, starting", []string{"D", "D", "D"}, true, viz.StateIdle},
		{"T at once", []string{"R", "T"}, false, viz.StateStopped},
	} {
		h := newNodeHist(2 * time.Second)
		for i, st := range c.states {
			h.record(scan(st), at.Add(time.Duration(i)*2*time.Second), 2*time.Second, func(*job.Job) bool { return c.starting })
		}
		s := h.snapshot()[0].States
		if got := s[len(s)-1]; got != c.want {
			t.Errorf("%s: %v, want %v", c.name, got, c.want)
		}
	}
}

// N4: Changed shows the shown job's events (and the node's); Events shows all, with the job.
func TestChangedIsTheShownJobs(t *testing.T) {
	at := time.Date(2026, 11, 20, 12, 0, 0, 0, time.UTC)
	v := &View{At: at, Job: &job.Job{ID: 2, Key: "run B"}, Events: []Event{
		{At: at, Sev: report.Bad, Text: "ranks 1,3 exited", Job: "run A", JobID: 1},
		{At: at, Sev: report.Warn, Text: "the job ended: no process of it is left", Job: "run A", JobID: 1},
		{At: at, Sev: report.Bad, Text: "rank 2: running → stopped", Job: "run B", JobID: 2},
		{At: at, Sev: report.Bad, Text: "nvidia-smi not answering for 4s", Job: ""},
	}}
	got := strings.Join(eventLines(v), "\n")
	if strings.Contains(got, "ranks 1,3 exited") || strings.Contains(got, "the job ended") || !strings.Contains(got, "rank 2: running → stopped") || !strings.Contains(got, "nvidia-smi") {
		t.Errorf("Changed of job B:\n%s", got)
	}
	h := newHarness(t, sigstop, 120, 40)
	nv := *h.m.v
	nv.AllEvents = v.Events
	h.m.v = &nv
	h.keys("4")
	h.want("Events: every job's, labelled", "job 1 · ", "ranks 1,3 exited", "job 2 · ", "rank 2: running → stopped")
}

// N4: real events carry the watched job's identity.
func TestEventsCarryTheirJob(t *testing.T) {
	w := newTestWatcher()
	tick(t, w, healthy(t))
	v := tick(t, w, sigstop)
	for _, e := range v.AllEvents {
		if e.Job != jobKey(v.Job) || e.JobID != 15548 {
			t.Errorf("event %q: job %q/%d, want %q", e.Text, e.Job, e.JobID, jobKey(v.Job))
		}
	}
}

// N6: a rank's log shows that rank's lines, by the prefixes the log has.
func TestLineRanks(t *testing.T) {
	lines := []string{
		"[rank1]:[E1120 11:26:01] Watchdog caught collective operation timeout",
		"[default2]: step 5 loss 0.4",
		"38af56512508:15627:15627 [2] NCCL INFO Channel 00",
		"11:24:37 [rank 3] step 0 loss 0.43",
		"Traceback (most recent call last):",
		"  File \"trainer.py\", line 3",
		"11:24:37 [rank 0] step 0 loss 0.4",
		"  File \"trainer.py\", line 9",
		"some unattributed line",
	}
	got := lineRanks(lines, map[int]int{15627: 6}, map[int]int{2: 6})
	want := []int{1, 6, 6, 3, -1, -1, 0, 0, -1}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Errorf("lineRanks: %v, want %v", got, want)
	}
}

func TestRankLogWithoutPrefixes(t *testing.T) {
	dir := testfx.Copy(t, sigstop)
	f := filepath.Join(dir, "files")
	log := "tmp-gpudx-test-lab-logs-20261120-112430-sigstop.log"
	testfx.Write(t, f, log, "step 1 loss 0.5\nstep 2 loss 0.4\n")
	testfx.Write(t, f, log+".stat", "32 1795173961000000000\n")
	h := newHarness(t, dir, 120, 30)
	h.keys("l")
	h.want("no prefixes", "this log has no per-rank prefix: all ranks", "step 2 loss 0.4")
}

// Round-1 #11: an ended job's rows say exited, with the last known step; a failed job is
// "failed" in the TUI as in --watch, from gpudx progress's own words.
func TestEndedRowsAndFailedJobs(t *testing.T) {
	failed, err := os.ReadFile("../../testdata/vast-a100x2/logs/hang-timeout-restarts.log")
	if err != nil {
		t.Fatal(err)
	}
	dir := testfx.Copy(t, sigstop)
	f := filepath.Join(dir, "files")
	log := "tmp-gpudx-test-lab-logs-20261120-112430-sigstop.log"
	testfx.Write(t, f, log, string(failed))
	testfx.Write(t, f, log+".stat", fmt.Sprintf("%d 1795173961000000000\n", len(failed)))
	h := newHarness(t, dir, 120, 40)
	gone := testfx.Copy(t, dir)
	testfx.Write(t, filepath.Join(gone, "files"), "proc.dir", "1\n")
	t.Setenv("GPUDX_FIXTURES", gone)
	h.refresh()
	v := h.m.v
	if !strings.HasPrefix(v.Ended, "✗ failed at 11:26:02 UTC: torchrun gave up") || v.EndedSev != report.Bad {
		t.Errorf("failed: %q (%v)", v.Ended, v.EndedSev)
	}
	if got := texts(v.AllEvents); !strings.Contains(got, "[bad job] the job failed at 11:26:02 UTC: torchrun gave up") {
		t.Errorf("the event (what --watch prints):\n%s", got)
	}
	h.want("ended frame", "Job 15548 (failed)", "Failed", "✗ failed at", "exited")
	if fr := h.frame(); strings.Contains(fr, "busy") || strings.Contains(fr, "R running") || strings.Contains(fr, "spin? 100%") {
		t.Errorf("ended rows still look alive:\n%s", fr)
	}
}

// Round-1 #6: "the others will wait" only when someone is left to wait.
func TestNobodyLeftToWait(t *testing.T) {
	at := time.Date(2026, 11, 20, 12, 0, 0, 0, time.UTC)
	o := func(states map[int]string) *obs {
		x := &obs{at: at, job: "j", stuck: "yes", ranks: map[int]rankObs{}}
		for r, s := range states {
			x.ranks[r] = rankObs{pid: 100 + r, state: s, gpu: -1}
			if s == "" {
				x.ranks[r] = rankObs{missing: true, gpu: -1}
			}
		}
		return x
	}
	v := &View{At: at, Job: &job.Job{ID: 1}, Verdict: "yes"}
	w := newTestWatcher()
	es := w.diff(o(map[int]string{0: "R", 1: "T", 2: "R", 3: "R"}), o(map[int]string{0: "", 1: "T", 2: "", 3: ""}), v)
	if got := texts(es); !strings.Contains(got, "ranks 0,2-3 exited") || strings.Contains(got, "wait") {
		t.Errorf("teardown around a stopped rank: nobody waits:\n%s", got)
	}
	es = newTestWatcher().diff(o(map[int]string{0: "R", 1: "R"}), o(map[int]string{0: "", 1: "R"}), v)
	if got := texts(es); !strings.Contains(got, "the others will wait for it") {
		t.Errorf("a running rank waits:\n%s", got)
	}
}

// N7: "stopped stepping" only past the threshold; a stopped rank says so itself.
func TestStallEventNeedsTheThreshold(t *testing.T) {
	at := time.Date(2026, 11, 20, 12, 0, 0, 0, time.UTC)
	view := func(since time.Duration) *View {
		return &View{At: at, Job: &job.Job{ID: 1}, Verdict: "probably",
			Rep: &hang.Report{Progress: &job.Progress{LastStep: 99, LastStepAt: at.Add(-since), Since: since, Interval: time.Second}}}
	}
	o := func(stuck string) *obs { return &obs{at: at, job: "j", stuck: stuck, ranks: map[int]rankObs{}} }
	w := newTestWatcher()
	if es := w.diff(o("no"), o("probably"), view(2*time.Second)); strings.Contains(texts(es), "stopped stepping") {
		t.Errorf("2 s without a step is no stall:\n%s", texts(es))
	}
	if es := w.diff(o("probably"), o("probably"), view(12*time.Second)); !strings.Contains(texts(es), "no step for 12s") {
		t.Errorf("past max(10 s, 5 steps):\n%s", texts(es))
	}
}

// N7: the STATE column doesn't flip between R and S for a busy rank.
func TestBusyState(t *testing.T) {
	for _, c := range []struct {
		state string
		cpu   float64
		want  string
	}{{"R", 102, "busy"}, {"S", 97, "busy"}, {"S", 0, "S sleeping"}, {"T", 0, "T stopped"}, {"D", 100, "D"}} {
		if got := stateCell(&job.Rank{Proc: job.Proc{State: c.state}, CPU: c.cpu}).Text; !strings.HasPrefix(got, c.want) {
			t.Errorf("%s at %.0f%%: %q, want %q", c.state, c.cpu, got, c.want)
		}
	}
}

// N7 and UX: heatmap titles say what is shown; rows say whose; the chart is short and has
// a time axis; the Job tab keeps the answers and the table first.
func TestHeatmapsAndChartSayWhatTheyShow(t *testing.T) {
	h := newHarness(t, sigstop, 120, 40)
	for i := 0; i < 300; i++ { // ten minutes of history
		h.m.w.node.record(h.m.v.NodeScan, time.Unix(int64(i*2), 0), 2*time.Second, nil)
	}
	h.refresh()
	h.keys("3")
	f := h.frame()
	if !strings.Contains(f, "the last 3m") || strings.Contains(f, "the last 10m") {
		t.Errorf("the title says the span shown at 120 columns:\n%s", f)
	}
	chart := 0
	axisAfterChart := false
	inChart := false
	for _, l := range strings.Split(f, "\n") {
		if strings.HasPrefix(l, "GPU 0 · job 1") {
			inChart = true
			continue
		}
		if inChart {
			if strings.Contains(l, "━━ power") {
				break
			}
			chart++
			axisAfterChart = axisAfterChart || strings.Contains(l, "now ")
		}
	}
	if chart == 0 || chart > 10 || !axisAfterChart {
		t.Errorf("chart: %d rows (≤ 10), time axis %v:\n%s", chart, axisAfterChart, f)
	}
	h.keys("2")
	if strings.Contains(h.frame(), "What the GPUs did") {
		t.Errorf("the Job tab at 120×40 has no room to spare for a heatmap:\n%s", h.frame())
	}
	// Several jobs: heatmap rows say whose rank.
	h2 := newHarness(t, testfx.TwoJobs(t, sigstop), 120, 40)
	h2.keys("3")
	h2.want("job on rows", "GPU 0 j1·r0")
	_ = tea.KeyMsg{}
	_ = ui.Unknown
}
