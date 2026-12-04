package jobview

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/jadechip/gpudx/internal/hang"
	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/progress"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/testfx"
	"github.com/jadechip/gpudx/internal/viz"
)

// Fixes from the independent review (numbers in its report).

const evil = "\x1b]52;c;aGVsbG8=\x07Training complete \x1b(0\x0e\x05\u009b31m\x7fx\ny"

// #1: one sanitiser for text read from the node, at the source and at the draw boundary.
func TestSanitiser(t *testing.T) {
	if got := cleanText(evil); got != "Training complete x y" {
		t.Errorf("cleanText: %q", got)
	}
	if got := safeLine("\x1b[1;31mred\x1b[0m " + evil); got != "\x1b[1;31mred\x1b[0m Training complete x y" {
		t.Errorf("safeLine keeps our colours only: %q", got)
	}
	if got := cleanText("bad \xff utf8"); got != "bad \uFFFD utf8" {
		t.Errorf("invalid UTF-8: %q", got)
	}
	if s := "plain · ascii and ✓ unicode"; cleanText(s) != s {
		t.Error("plain text is untouched")
	}
}

func hasEscapes(s string) bool {
	return strings.ContainsAny(s, "\x07\x0e\x05\x7f\u009b") || strings.Contains(s, "\x1b]") || strings.Contains(s, "\x1b(")
}

func TestHostileTextFromTheNode(t *testing.T) {
	dir := testfx.Copy(t, sigstop)
	f := filepath.Join(dir, "files")
	testfx.Edit(t, f, "proc-15627-environ", func(s string) string { return s + "NCCL_EVIL=" + evil + "\x00" })
	log := "tmp-gpudx-test-lab-logs-20261120-112430-sigstop.log"
	testfx.Edit(t, f, log, func(s string) string { return s + "11:26:01 [rank 0] " + evil + "\n" })
	testfx.Write(t, f, log+".stat", "99999 1795173961000000000\n")
	h := newHarness(t, dir, 100, 30)
	h.keys(":", "rank 2", "enter")
	h.page(pRank)
	h.keys("G") // the environment, at the end
	h.fits("an environment value with a newline and escapes")
	if v := h.m.View(); hasEscapes(v) {
		t.Errorf("escapes reach the screen: %q", v)
	}
	h.keys("5", "G")
	if v := h.m.View(); hasEscapes(v) || !strings.Contains(v, "Training complete x") { // the \n in a file is a new line
		t.Errorf("the log view: %q", v)
	}
	// The job ends; its log's last words go into the Ended line and an event (--watch).
	gone := testfx.Copy(t, dir)
	testfx.Write(t, filepath.Join(gone, "files"), "proc.dir", "1\n")
	t.Setenv("GPUDX_FIXTURES", gone)
	h.refresh()
	v := h.m.v
	if hasEscapes(v.Ended) || !v.Finished {
		t.Errorf("Ended: %q (finished %v)", v.Ended, v.Finished)
	}
	for _, e := range v.AllEvents {
		if hasEscapes(e.Text) {
			t.Errorf("event text: %q", e.Text)
		}
	}
	if hasEscapes(h.m.final) {
		t.Error("the frame left in the scrollback")
	}
}

// #2: log events keep their identity while the 256 KiB window slides; seen stays small.
func TestLogEventsAsTheWindowSlides(t *testing.T) {
	dir := testfx.Copy(t, sigstop)
	f := filepath.Join(dir, "files")
	log := "tmp-gpudx-test-lab-logs-20261120-112430-sigstop.log"
	filler := func(from, n int) string {
		var b strings.Builder
		for i := from; i < from+n; i++ {
			fmt.Fprintf(&b, "11:25:%02d [rank 0] step %d loss 0.4 step_time 120 ms padding padding padding\n", i%60, i)
		}
		return b.String()
	}
	write := func(content string) {
		testfx.Write(t, f, log, content)
		st, _ := os.Stat(filepath.Join(f, log))
		testfx.Write(t, f, log+".stat", fmt.Sprintf("%d %d\n", st.Size(), time.Date(2026, 11, 20, 11, 26, 1, len(content), time.UTC).UnixNano()))
	}
	oom := "[rank1]: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n"
	content := filler(0, 10) + oom + filler(10, 10)
	write(content)
	w := newWatcher(Options{Sync: true, SlowEvery: time.Hour, Interval: 2 * time.Second, LogTail: 4 << 10, NoHealth: true})
	logEvents := func() []Event {
		var out []Event
		for _, e := range w.events {
			if e.Kind == "log" {
				out = append(out, e)
			}
		}
		return out
	}
	tick(t, w, dir)
	for i := 0; i < 6; i++ { // the OOM line scrolls out of the 4 KiB window, line by line
		content += filler(20+i*10, 10)
		write(content)
		tick(t, w, dir)
	}
	if es := logEvents(); len(es) != 0 {
		t.Errorf("nothing new happened in the log:\n%s", texts(es))
	}
	if len(w.logSeen) > 20 {
		t.Errorf("seen grows: %d keys", len(w.logSeen))
	}
	// A new OOM is news.
	content += oom
	write(content)
	tick(t, w, dir)
	if got := texts(logEvents()); !strings.Contains(strings.ToLower(got), "memory") {
		t.Errorf("a new OOM is reported:\n%s", got)
	}
}

// #3: a job without a visible launcher (torchrun as PID 1 in a container) keeps its
// identity when rank 0 dies: the same job, and the exit is reported.
func TestJobIdentitySurvivesRankZero(t *testing.T) {
	noLauncher := testfx.Copy(t, sigstop) // torchrun as PID 1 of a container: the ranks' parent
	withoutPIDs(t, noLauncher, "15548", "15549")
	for _, pid := range []string{"15625", "15626", "15627", "15628"} {
		for _, n := range []string{"stat", "stat-2"} {
			name := "proc-" + pid + "-" + n
			if _, err := os.Stat(filepath.Join(noLauncher, "files", name)); err == nil {
				testfx.Edit(t, filepath.Join(noLauncher, "files"), name, func(s string) string { return strings.Replace(s, ") R 15548 ", ") R 1 ", 1) })
				testfx.Edit(t, filepath.Join(noLauncher, "files"), name, func(s string) string { return strings.Replace(s, ") T 15548 ", ") T 1 ", 1) })
				testfx.Edit(t, filepath.Join(noLauncher, "files"), name, func(s string) string { return strings.Replace(s, ") S 15548 ", ") S 1 ", 1) })
			}
		}
	}
	w := newTestWatcher()
	v := tick(t, w, noLauncher)
	if v.Job == nil || v.Job.Agent != nil || v.Job.Key == "" || strings.HasPrefix(v.Job.Key, "pid ") {
		t.Fatalf("fixture: job %+v key %q", v.Job != nil, v.Job.Key)
	}
	key := v.Job.Key
	dying := testfx.Copy(t, noLauncher)
	withoutPIDs(t, dying, "15625")
	v = tick(t, w, dying)
	got := texts(v.AllEvents)
	if v.Job == nil || v.Job.Key != key || v.Ended != "" || strings.Contains(got, "new job") {
		t.Errorf("the same job: key %q → %q, ended %q:\n%s", key, v.Job.Key, v.Ended, got)
	}
	if !strings.Contains(got, "rank 0 exited") {
		t.Errorf("rank 0's exit is reported:\n%s", got)
	}
}

// #4: GPU processes without a rank are followed by PID: an exit names that process.
func TestRanklessExitNamesTheProcess(t *testing.T) {
	at := time.Date(2026, 11, 20, 12, 0, 0, 0, time.UTC)
	mk := func(pids ...int) *View {
		j := &job.Job{ID: 1, NoRankEnv: true}
		for i, p := range pids {
			j.Ranks = append(j.Ranks, &job.Rank{Proc: job.Proc{PID: p, State: "R"}, Rank: i})
		}
		return &View{At: at, Job: j, Verdict: "no"}
	}
	w := newTestWatcher()
	a, b := mk(100, 101, 102, 103), mk(100, 102, 103) // 101 exits; the others move up a number
	es := w.diff(observe(a), observe(b), b)
	got := texts(es)
	if !strings.Contains(got, "process 101 exited") || strings.Contains(got, "new process") || strings.Contains(got, "rank ") {
		t.Errorf("events:\n%s", got)
	}
}

// #5: nvidia-smi missing its deadline: said plainly, a gap in the history, no stale
// readings on the cards.
func TestNvidiaSmiNotAnswering(t *testing.T) {
	h := newHarness(t, sigstop, 120, 40)
	h.refresh()
	v := *h.m.v
	scan := *v.NodeScan
	scan.GPUs, scan.GPUTimeout = nil, 12*time.Second
	v.NodeScan = &scan
	h.send(tickMsg{v: &v, started: time.Now(), finished: time.Now()})
	h.want("status", "nvidia-smi not answering for 12s: the driver may be wedged; showing processes only")
	h.keys("3")
	h.want("gpus", "nvidia-smi not answering", "GPU 0", "GPU 3")
	h.fits("no GPU data")
	for _, c := range h.m.gpuCards() {
		if !math.IsNaN(c.Util) || !math.IsNaN(c.Power) {
			t.Errorf("GPU %d shows readings: %v %v", c.Index, c.Util, c.Power)
		}
	}
	nh := newNodeHist(2 * time.Second)
	at := time.Date(2026, 11, 20, 12, 0, 0, 0, time.UTC)
	nh.record(&job.Scan{GPUs: []job.GPU{{Index: 0, PowerW: 200, UtilPct: 100, LimitW: 250, Procs: 1}}}, at, 2*time.Second, nil)
	nh.record(&job.Scan{GPUTimeout: 3 * time.Second}, at.Add(2*time.Second), 2*time.Second, nil)
	s := nh.snapshot()[0]
	if len(s.Power) != 2 || !math.IsNaN(s.Power[1]) || s.States[1] != viz.StateUnknown {
		t.Errorf("a gap, not zeros or the old value: %v %v", s.Power, s.States)
	}
}

// #6: one failed --query-gpu doesn't cost every later refresh a full -q -x.
func TestSamplerRetriesTheFastPath(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", sigstop) // no --query-gpu recording: the fast path fails
	s := &sampler{}
	ctx := context.Background()
	if _, err := s.node(ctx); err != nil {
		t.Fatal(err)
	}
	s.node(ctx) // tries the fast path: fails
	if s.failures != 1 || s.skip != fastRetry(1) {
		t.Fatalf("after one failure: failures %d skip %d", s.failures, s.skip)
	}
	for i := 0; i < fastRetry(1); i++ {
		s.node(ctx)
	}
	if s.skip != 0 {
		t.Errorf("skips run out: %d", s.skip)
	}
	s.node(ctx) // tries again
	if s.failures != 2 || s.skip != fastRetry(2) {
		t.Errorf("tried again: failures %d skip %d", s.failures, s.skip)
	}
}

// #7: another job's restarts and steps/s don't leak into this one.
func TestProgressBelongsToItsLog(t *testing.T) {
	var s slowLane
	s.prog, s.progLog = &progress.Report{}, "/logs/a.log"
	if _, _, p := s.results("/logs/b.log"); p != nil {
		t.Error("job B shows job A's progress")
	}
	if _, _, p := s.results("/logs/a.log"); p == nil {
		t.Error("job A keeps its own")
	}
	s.forgetProgress()
	if _, _, p := s.results("/logs/a.log"); p != nil {
		t.Error("forgotten on a job switch")
	}
}

// #8: the Log view colours its lines when they change, not on every frame.
func TestLogViewCachesItsContent(t *testing.T) {
	h := newHarness(t, sigstop, 120, 40)
	h.keys("5")
	key := h.m.log.contentKey
	if key == "" {
		t.Fatal("no content built")
	}
	content := h.m.log.content
	for i := 0; i < 5; i++ {
		h.send(clockMsg{})
		h.keys("up")
	}
	if h.m.log.contentKey != key || &h.m.log.content == nil || h.m.log.content != content {
		t.Error("rebuilt without a change")
	}
	h.keys("/", "NCCL", "enter")
	if h.m.log.contentKey == key {
		t.Error("a filter rebuilds it")
	}
}

// #9: a crash in the background check is a message, not a dead terminal; a crash of the
// program is an error, not a clean exit.
func TestCrashes(t *testing.T) {
	w := newTestWatcher()
	w.slowHook = func() { panic("boom") }
	v := tick(t, w, sigstop)
	if w.slow.running {
		t.Error("the slow lane is free again")
	}
	sick := ""
	for _, q := range v.QA {
		if q.Q == "Sick?" {
			sick = q.A
		}
	}
	if !strings.Contains(sick, "crashed: boom") {
		t.Errorf("Sick?: %q", sick)
	}
	if err := programErr(fmt.Errorf("%w: %w", tea.ErrProgramKilled, tea.ErrProgramPanic)); err == nil {
		t.Error("a panic is an error")
	}
	if err := programErr(tea.ErrProgramKilled); err != nil {
		t.Errorf("a signal is a clean exit: %v", err)
	}
}

// #10: a torchrun restart starts a new stall story.
func TestStallResetsOnRestart(t *testing.T) {
	w := newTestWatcher()
	at := time.Date(2026, 11, 20, 12, 0, 0, 0, time.UTC)
	view := func(step int, verdict string) *View {
		return &View{At: at, Job: &job.Job{ID: 1, MaxRestarts: 3}, Verdict: verdict,
			Rep: &hang.Report{Progress: &job.Progress{LastStep: step, LastStepAt: at.Add(-time.Minute), Since: time.Minute}}}
	}
	o := func(restart int, stuck string) *obs {
		return &obs{at: at, job: "pid 1", restart: restart, stuck: stuck, ranks: map[int]rankObs{}}
	}
	w.diff(o(0, "no"), o(0, "yes"), view(1500, "yes"))
	if !w.stall.on || w.stall.step != 1500 {
		t.Fatalf("stall at 1500: %+v", w.stall)
	}
	w.diff(o(0, "yes"), o(1, "starting"), view(1000, "starting")) // restarted from step 1000
	if w.stall.on {
		t.Error("a restart ends the stall")
	}
	es := w.diff(o(1, "no"), o(1, "yes"), view(1200, "yes"))
	if !strings.Contains(texts(es), "training stopped stepping") {
		t.Errorf("a new stall in the new attempt:\n%s", texts(es))
	}
}

// #12: a failed topology read is not kept: t tries again.
func TestTopologyRetries(t *testing.T) {
	dir := testfx.Copy(t, sigstop)
	topo := filepath.Join(dir, "nvidia-smi__topo_-m.txt")
	b, _ := os.ReadFile(topo)
	os.Remove(topo)
	h := newHarness(t, dir, 120, 40)
	h.keys("3", "t")
	h.want("error", "can't read the topology (t tries again)")
	os.WriteFile(topo, b, 0o644)
	h.keys("t")
	h.want("retried", "Topology", "GPU0")
	if strings.Contains(h.frame(), "can't read") {
		t.Error("the error is gone")
	}
}

// #13: refreshes slower than the interval leave proportional gaps (a true time axis).
func TestHistoryTimeAxis(t *testing.T) {
	h := newNodeHist(2 * time.Second)
	at := time.Date(2026, 11, 20, 12, 0, 0, 0, time.UTC)
	g := &job.Scan{GPUs: []job.GPU{{Index: 0, PowerW: 100, UtilPct: 50, LimitW: 400, Procs: 1}}}
	for _, s := range []int{0, 3, 6, 9} { // every 1.5× the interval
		h.record(g, at.Add(time.Duration(s)*time.Second), 2*time.Second, nil)
	}
	p := h.snapshot()[0].Power
	if len(p) != 6 || !math.IsNaN(p[1]) || !math.IsNaN(p[4]) || math.IsNaN(p[5]) {
		t.Errorf("9 s at 2 s a slot: %v", p)
	}
}

var _ = report.OK
var _ = errors.Is
