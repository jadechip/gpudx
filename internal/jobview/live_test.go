package jobview

import (
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/jadechip/gpudx/internal/hang"
	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/testfx"
	"github.com/jadechip/gpudx/internal/ui"
)

// Regressions from the field test on the real 4× A100 box (numbers in the report).

// procDir rewrites a fixture's process list without the given PIDs.
func withoutPIDs(t *testing.T, dir string, pids ...string) {
	t.Helper()
	drop := map[string]bool{}
	for _, p := range pids {
		drop[p] = true
	}
	testfx.Edit(t, filepath.Join(dir, "files"), "proc.dir", func(s string) string {
		var keep []string
		for _, l := range strings.Split(strings.TrimSpace(s), "\n") {
			if !drop[strings.TrimSpace(l)] {
				keep = append(keep, l)
			}
		}
		return strings.Join(keep, "\n") + "\n"
	})
}

// freshFreeze is the sigstop recording 4 s after the last step: rank 2 already stopped,
// its endpoint silent, but no step overdue yet.
func freshFreeze(t *testing.T) string {
	dir := testfx.Copy(t, sigstop)
	testfx.Write(t, filepath.Join(dir, "files"), "gpudx-clock", "2026-11-20T11:25:05Z\n")
	return dir
}

// inD is a copy of dir with rank 2 (PID 15627) in D state inside the NVIDIA driver.
func inD(t *testing.T, dir string) string {
	out := testfx.Copy(t, dir)
	f := filepath.Join(out, "files")
	re := regexp.MustCompile(`^(15627 \(python\)) [RST] `)
	for _, n := range []string{"proc-15627-stat", "proc-15627-stat-2", "proc-15627-task-15627-stat"} {
		if _, err := os.Stat(filepath.Join(f, n)); err == nil {
			testfx.Edit(t, f, n, func(s string) string { return re.ReplaceAllString(s, "$1 D ") })
		}
	}
	testfx.Write(t, f, "proc-15627-wchan", "os_acquire_rwlock_read")
	return out
}

func qaText(qa []report.QA) string {
	var b strings.Builder
	for _, q := range qa {
		b.WriteString(q.Q + " " + q.A + "\n")
	}
	return b.String()
}

// #5: Stuck? never says "no" while Who? names a frozen rank.
func TestStuckNeverNoBesideAFrozenRank(t *testing.T) {
	w := newTestWatcher()
	v := tick(t, w, freshFreeze(t))
	if v.Rep.Stuck != "no" {
		t.Fatalf("the fixture: hang alone says %q (4 s after the last step)", v.Rep.Stuck)
	}
	if v.Verdict != "probably" || !strings.HasPrefix(v.QA[0].A, "probably: rank 2 (PID 15627) is stopped") {
		t.Errorf("Stuck? with a stopped rank: %s", qaText(v.QA))
	}
	if len(v.QA) < 4 || v.QA[1].Q != "Who?" {
		t.Errorf("trouble shows Who?/Where?/Back?: %s", qaText(v.QA))
	}
}

// liveView is a job with one old rank and the given hang verdict.
func liveView(age time.Duration, rep *hang.Report) *View {
	at := time.Date(2026, 11, 20, 12, 0, 0, 0, time.UTC)
	j := &job.Job{ID: 1, Launcher: "torchrun", Ranks: []*job.Rank{{Proc: job.Proc{PID: 10, State: "R", Started: at.Add(-age)}, Rank: 0}}}
	rep.QA = append(rep.QA, report.QA{Q: "Stuck?", A: "from hang"}, report.QA{Q: "Who?", A: "rank 0"}, report.QA{Q: "Back?", A: "restart the job"})
	return &View{At: at, Job: j, Rep: rep}
}

// #5: "probably" after max(10 s, 5× the cadence), not hang's 30 s floor.
func TestStuckFollowsTheCadence(t *testing.T) {
	at := time.Date(2026, 11, 20, 12, 0, 0, 0, time.UTC)
	for _, c := range []struct {
		since, interval time.Duration
		want            string
	}{{14 * time.Second, time.Second, "probably"}, {5 * time.Second, time.Second, "no"}, {14 * time.Second, 6 * time.Second, "no"}, {31 * time.Second, 6 * time.Second, "probably"}} {
		v := liveView(10*time.Minute, &hang.Report{Stuck: "no", Progress: &job.Progress{LastStep: 367, LastStepAt: at.Add(-c.since), Since: c.since, Interval: c.interval}})
		qa := newTestWatcher().answers(v, nil)
		if v.Verdict != c.want {
			t.Errorf("no step for %s, normally every %s: %q, want %q (%s)", c.since, c.interval, v.Verdict, c.want, qaText(qa))
		}
		if c.want == "probably" && (len(qa) != 4 || !strings.HasPrefix(qa[0].A, "probably: no step for")) {
			t.Errorf("probably shows the answers: %s", qaText(qa))
		}
	}
}

// #1: no Who?/Where?/Back? while the job starts (hang decides it: job.Starting), and the
// live view keeps hang's words instead of falling through to "unknown".
func TestStartingIsNotAHang(t *testing.T) {
	v := liveView(30*time.Second, &hang.Report{Stuck: "starting", Starting: true, Progress: &job.Progress{LastStep: -1}})
	v.Rep.QA[0].A = "starting: CUDA is initialising the GPUs (inside the NVIDIA driver) · ranks up 30s, no step logged yet in this attempt"
	qa := newTestWatcher().answers(v, nil)
	if v.Verdict != "starting" || len(qa) != 2 || !strings.HasPrefix(qa[0].A, "starting: CUDA is initialising") {
		t.Errorf("starting: %q %s", v.Verdict, qaText(qa))
	}
	// A rank that stops while the job starts is no start-up noise.
	v = liveView(30*time.Second, &hang.Report{Stuck: "starting", Starting: true, Progress: &job.Progress{LastStep: -1},
		Odd: &job.OddOneOut{Rank: 0, Reasons: []job.Anomaly{{Kind: "stopped", Text: "rank 0 (PID 10) is stopped (state T)"}}}})
	v.Rep.QA[0].A = "probably: rank 0 (PID 10) is stopped (state T) (starting: ranks up 30s)"
	if qa = newTestWatcher().answers(v, nil); v.Verdict != "probably" || len(qa) < 4 {
		t.Errorf("a stopped rank at start: %q %s", v.Verdict, qaText(qa))
	}
	// Five minutes in, a rank stuck in the driver (D at both ends of the CPU sample) is.
	v = liveView(5*time.Minute, &hang.Report{Stuck: "unknown", Progress: &job.Progress{LastStep: -1},
		Odd: &job.OddOneOut{Rank: 0, Reasons: []job.Anomaly{{Kind: "io", Text: "rank 0 (PID 10) is stuck inside the NVIDIA driver (state D)"}}}})
	v.Job.Ranks[0].State, v.Job.Ranks[0].StateEnd = "D", "D"
	if qa = newTestWatcher().answers(v, nil); v.Verdict != "probably" {
		t.Errorf("stuck in the driver: %q %s", v.Verdict, qaText(qa))
	}
	// D at the start of the sample only: a moment in the kernel.
	v.Job.Ranks[0].StateEnd = "S"
	if qa = newTestWatcher().answers(v, nil); v.Verdict == "probably" {
		t.Errorf("D gone by the end of the sample: %q %s", v.Verdict, qaText(qa))
	}
}

func TestDStateHoldsTwoRefreshes(t *testing.T) {
	w := newTestWatcher()
	base := healthy(t)
	tick(t, w, base)
	d := inD(t, base)
	v := tick(t, w, d)
	if v.Job.Rank(2).State != "D" {
		t.Fatalf("fixture: rank 2 in state %q", v.Job.Rank(2).State)
	}
	if v.Verdict != "no" || len(v.QA) != 2 {
		t.Errorf("one refresh in D is not a hang: %q %s", v.Verdict, qaText(v.QA))
	}
	v = tick(t, w, d)
	if v.Verdict != "probably" || len(v.QA) < 4 {
		t.Errorf("D for two refreshes: %q %s", v.Verdict, qaText(v.QA))
	}
}

// #3: between two torchrun attempts the ranks are gone but the agent lives: restarting,
// not ended, and the job stays selected.
func TestRestartGapIsNotTheEnd(t *testing.T) {
	w := newTestWatcher()
	tick(t, w, sigstop)
	gap := testfx.Copy(t, sigstop)
	withoutPIDs(t, gap, "15625", "15626", "15627", "15628")
	v := tick(t, w, gap)
	if v.Ended != "" || !strings.Contains(v.Restarting, "torchrun (PID 15548) is starting new ranks") || v.Verdict != "restarting" {
		t.Fatalf("restart gap: ended %q restarting %q verdict %q", v.Ended, v.Restarting, v.Verdict)
	}
	if strings.Contains(texts(v.AllEvents), "ended") {
		t.Errorf("no 'ended' event in a restart gap:\n%s", texts(v.AllEvents))
	}
	if len(v.Jobs) != 1 || v.Jobs[0].States != "restarting" || !v.Jobs[0].Watched {
		t.Errorf("the Jobs view keeps the job, restarting: %+v", v.Jobs)
	}
	if !strings.HasPrefix(v.QA[0].A, "restarting:") {
		t.Errorf("Stuck? says restarting: %s", qaText(v.QA))
	}
	v = tick(t, w, sigstop)
	if v.Job == nil || v.Job.ID != 15548 || v.Restarting != "" || v.Ended != "" {
		t.Errorf("the ranks are back: job %v restarting %q ended %q", v.Job != nil, v.Restarting, v.Ended)
	}
	// The agent gone too: now it ended.
	end := testfx.Copy(t, sigstop)
	testfx.Write(t, filepath.Join(end, "files"), "proc.dir", "1\n")
	if v = tick(t, w, end); v.Ended == "" {
		t.Error("agent gone: ended")
	}
}

// #11: a clean finish is finished, not ended, and the ended frame drops the live answers.
func TestCleanFinish(t *testing.T) {
	fin := testfx.Copy(t, sigstop)
	f := filepath.Join(fin, "files")
	log := "tmp-gpudx-test-lab-logs-20261120-112430-sigstop.log"
	testfx.Edit(t, f, log, func(s string) string { return s + "11:26:01 [rank 0] training finished\n" })
	st, _ := os.Stat(filepath.Join(f, log))
	testfx.Write(t, f, log+".stat", strings.Replace("SIZE 1795173961000000000\n", "SIZE", itoaPlain(st.Size()), 1))
	w := newTestWatcher()
	tick(t, w, fin)
	gone := testfx.Copy(t, fin)
	testfx.Write(t, filepath.Join(gone, "files"), "proc.dir", "1\n")
	v := tick(t, w, gone)
	if !v.Finished || !strings.HasPrefix(v.Ended, "✓ finished at 11:26:02 UTC after step 199") || v.EndedSev != report.OK {
		t.Errorf("finished: %v %q %v", v.Finished, v.Ended, v.EndedSev)
	}
	if len(v.QA) != 0 {
		t.Errorf("an ended frame drops the live answers: %s", qaText(v.QA))
	}
	if got := texts(v.AllEvents); !strings.Contains(got, "[ok job] the job finished at") {
		t.Errorf("finish event:\n%s", got)
	}
	out := strings.Join(render(v, layout{Width: 160}), "\n")
	if !strings.Contains(out, "Finished") || strings.Contains(out, "Stuck?") || strings.Contains(out, "checking") {
		t.Errorf("the frame:\n%s", out)
	}
}

func itoaPlain(n int64) string { return strings.ReplaceAll(commas(int(n)), ",", "") }

func TestEndedNamesTheLog(t *testing.T) {
	w := newTestWatcher()
	tick(t, w, sigstop)
	end := testfx.Copy(t, sigstop)
	testfx.Write(t, filepath.Join(end, "files"), "proc.dir", "1\n")
	v := tick(t, w, end)
	if !strings.Contains(v.Ended, "gpudx progress /tmp/gpudx-test/lab/logs/20261120-112430-sigstop.log") || strings.Contains(v.Ended, "LOG") {
		t.Errorf("the real log path, not LOG: %q", v.Ended)
	}
}

// #6: one event for ranks that exit together; one "stopped stepping" per stall; no
// "steps again" without a step.
func TestEventsWhileAJobDies(t *testing.T) {
	w := newTestWatcher()
	tick(t, w, healthy(t))
	tick(t, w, sigstop)
	tick(t, w, freshFreeze(t)) // probably
	v := tick(t, w, sigstop)   // yes again
	got := texts(v.AllEvents)
	if n := strings.Count(got, "training stopped stepping"); n != 1 {
		t.Errorf("one stall, %d events:\n%s", n, got)
	}
	if strings.Contains(got, "steps again") {
		t.Errorf("no step since: no 'steps again':\n%s", got)
	}
	dying := testfx.Copy(t, sigstop)
	withoutPIDs(t, dying, "15625", "15627", "15628")
	v = tick(t, w, dying)
	got = texts(v.AllEvents)
	if n := strings.Count(got, "exited: no process anymore"); n != 1 || !strings.Contains(got, "ranks 0,2-3 exited: no process anymore (was PID 15625,15627-15628); the others will wait for them") {
		t.Errorf("one grouped exit event:\n%s", got)
	}
}

// #6: an endpoint going quiet in a process that is shutting down is no freeze.
func TestEndpointOfAnExitingRank(t *testing.T) {
	w := newTestWatcher()
	base := healthy(t)
	tick(t, w, base)
	quiet := testfx.Copy(t, base)
	os.Remove(filepath.Join(quiet, "files", "http-http-127.0.0.1-8002-metrics"))
	v := tick(t, w, quiet) // rank 2 still R, its endpoint silent
	if strings.Contains(texts(v.AllEvents), "stopped answering") {
		t.Errorf("one silent refresh of a running rank is not reported:\n%s", texts(v.AllEvents))
	}
	gone := testfx.Copy(t, quiet)
	withoutPIDs(t, gone, "15627")
	v = tick(t, w, gone)
	got := texts(v.AllEvents)
	if strings.Contains(got, "stopped answering") || !strings.Contains(got, "rank 2 exited") {
		t.Errorf("it exited: no endpoint event:\n%s", got)
	}
	// Silent for two refreshes while running: reported, without "frozen".
	w = newTestWatcher()
	tick(t, w, base)
	tick(t, w, quiet)
	v = tick(t, w, quiet)
	if got := texts(v.AllEvents); !strings.Contains(got, "endpoint :8002 stopped answering (rank 2): not answering for two refreshes") {
		t.Errorf("silent twice:\n%s", got)
	}
}

// Start-up noise: while starting, Changed keeps quiet about states, GPUs and endpoints.
func TestQuietWhileStarting(t *testing.T) {
	w := newTestWatcher()
	at := time.Date(2026, 11, 20, 12, 0, 0, 0, time.UTC)
	v := &View{At: at, Job: &job.Job{ID: 1}}
	mk := func(state string, act insight.Activity, answers bool, stuck string) *obs {
		return &obs{at: at, job: "pid 1", stuck: stuck, ranks: map[int]rankObs{0: {pid: 10, state: state, act: act, gpu: 0, probed: true, answers: answers, port: 8000}}}
	}
	w.diff(mk("D", insight.Idle, false, "starting"), mk("D", insight.Idle, false, "starting"), v)
	var es []Event
	for i := 0; i < 3; i++ {
		es = append(es, w.diff(mk("D", insight.Idle, false, "starting"), mk("R", insight.Compute, true, "starting"), v)...)
	}
	if len(es) != 0 {
		t.Errorf("start-up transitions are quiet:\n%s", texts(es))
	}
	if es = w.diff(mk("R", insight.Compute, true, "starting"), mk("T", insight.Compute, true, "starting"), v); !strings.Contains(texts(es), "stopped") {
		t.Errorf("a rank stopping is never noise:\n%s", texts(es))
	}
}

// #13.
func TestSmallerFieldFixes(t *testing.T) {
	if d := describe(&job.Job{Launcher: "torchrun", RunID: "none", World: 4, RestartCount: -1, MaxRestarts: -1}); strings.Contains(d, "run none") {
		t.Errorf("no 'run none': %q", d)
	}
	g := &job.GPU{UtilPct: 0, PowerW: 48, LimitW: 250, Procs: 1, Activity: insight.Verdict{Activity: insight.Compute, Level: ui.Good}}
	if text, _ := activityText(g); text != "compute→idle 0% · 48 W" {
		t.Errorf("label and numbers agree: %q", text)
	}
	g.UtilPct, g.PowerW = 100, 240
	if text, _ := activityText(g); text != "compute 100% · 240 W" {
		t.Errorf("steady: %q", text)
	}
	// A refresh that sampled CPU itself is no baseline: the next shows "–", not a dip.
	w := newWatcher(Options{})
	r := &job.Rank{Proc: job.Proc{PID: 7}, CPU: 100, Ticks: 500, WorkerCPU: math.NaN()}
	w.sampled = true
	w.cpuDeltas(&job.Job{Ranks: []*job.Rank{r}}, time.Now())
	if _, ok := w.cpu[7]; ok {
		t.Error("no baseline from a sampled refresh")
	}
	if cpuText(math.NaN()) != "–" {
		t.Error("unknown CPU is –")
	}
}

// #13 / --watch: when the job you named ends and others run, say which (an unnamed
// watch moves on to a lone new job by itself: "a new job started").
func TestAnnouncesTheJobsThatReplaceIt(t *testing.T) {
	w := newWatcher(Options{Sync: true, SlowEvery: time.Nanosecond, Interval: 2 * time.Second, Pick: 15548})
	tick(t, w, sigstop)
	other := testfx.TwoJobs(t, sigstop)
	withoutPIDs(t, other, "15548", "15549", "15625", "15626", "15627", "15628")
	v := tick(t, w, other)
	if got := texts(v.AllEvents); !strings.Contains(got, "now on this node: job 1: torchrun on GPUs 0-3, launcher PID 16548 (gpudx job 1)") {
		t.Errorf("the replacing job is announced:\n%s", got)
	}
	if v = tick(t, w, other); strings.Count(texts(v.AllEvents), "now on this node") != 1 {
		t.Error("once")
	}
}
