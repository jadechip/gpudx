package progress

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/jadechip/gpudx/internal/logs"
	"github.com/jadechip/gpudx/internal/prom"
	"github.com/jadechip/gpudx/internal/report"
)

const fx4 = "../../testdata/vast-a100x4/"

var now = time.Date(2026, 11, 20, 12, 0, 0, 0, time.UTC)

func analyzeFile(t *testing.T, path string, o Options) *Report {
	t.Helper()
	ls, err := logs.Read([]string{path}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if o.Now.IsZero() {
		o.Now = now
	}
	return Analyze(context.Background(), ls, o)
}

func replayProm(t *testing.T, dir string) *prom.Client {
	t.Helper()
	t.Setenv("GPUDX_FIXTURES", dir)
	t.Setenv(prom.EnvURL, "")
	c, err := prom.Discover(context.Background(), "")
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func qa(r *Report, q string) report.QA {
	for _, x := range r.QA() {
		if x.Q == q {
			return x
		}
	}
	return report.QA{}
}

func TestProgress0726CrashFromLogsOnly(t *testing.T) {
	r := analyzeFile(t, fx4+"logs/20261120-072337-drill.log", Options{})
	if len(r.Attempts) != 2 {
		t.Fatalf("attempts = %+v", r.Attempts)
	}
	a0, a1 := r.Attempts[0], r.Attempts[1]
	if *a0.Resumed != 0 || a0.Last.Step != 1500 || a0.EndSev != report.Bad || !strings.HasPrefix(a0.Ended, "exception on rank 2: ValueError('shard-00006.tar") {
		t.Errorf("attempt 0 = %+v", a0)
	}
	if *a1.Resumed != 1500 || a1.First.Step != 1500 || a1.Last.Step != 69150 || a1.StepTime < 100*time.Millisecond || a1.StepsPerSec < 8 || a1.StepsPerSec > 8.6 {
		t.Errorf("attempt 1 = %+v", a1)
	}
	if r.Live || r.Verdict != "progressing" || !strings.Contains(r.VerdictText, "historical log") {
		t.Errorf("verdict = %s / %s", r.Verdict, r.VerdictText)
	}
	if q := qa(r, "Restarted?"); q.A != "yes, 1 time (07:26:52)" {
		t.Errorf("restarted = %q", q.A)
	}
	if q := qa(r, "Resumed from?"); q.A != "step 1500 — newest checkpoint unknown: pass --ckpt DIR; ≥0 steps redone" {
		t.Errorf("resumed = %q", q.A)
	}
}

// With the Prometheus answers recorded on the box: the newest checkpoint before the crash
// and the exact number of steps redone.
func TestProgress0726WithPrometheus(t *testing.T) {
	c := replayProm(t, fx4+"prom-0726")
	r := analyzeFile(t, fx4+"logs/20261120-072337-drill.log", Options{Prom: c})
	a1 := r.Attempts[1]
	if a1.Expected == nil || a1.Expected.Step != 1500 || !strings.Contains(a1.Expected.Source, "trainer_checkpoint_step") {
		t.Errorf("expected checkpoint = %+v", a1.Expected)
	}
	if a1.PrevMax == nil || *a1.PrevMax != 1536 || !a1.PrevExact || *a1.Redone != 36 {
		t.Errorf("redone: prev %v exact %v redone %v", a1.PrevMax, a1.PrevExact, a1.Redone)
	}
	if q := qa(r, "Resumed from?"); q.A != "step 1500 — newest checkpoint ✓; 36 steps redone" || q.Severity != report.OK {
		t.Errorf("resumed = %+v", q)
	}
	if r.Prom == nil || r.Prom.LastStep == nil || len(r.Prom.Lagging) != 0 {
		t.Errorf("prom evidence = %+v", r.Prom)
	}
}

// The 10:22 mismatch: the dying attempt logged step 1050 after Prometheus' last scrape.
func TestProgress1022TakesTheHigherOfLogAndPrometheus(t *testing.T) {
	c := replayProm(t, fx4+"prom-1022")
	r := analyzeFile(t, fx4+"logs/20261120-102041-drill.log", Options{Prom: c})
	a1 := r.Attempts[1]
	if *a1.Resumed != 1000 || a1.Expected == nil || a1.Expected.Step != 1000 || *a1.PrevMax != 1050 || *a1.Redone != 50 {
		t.Errorf("attempt 1 = %+v (expected %+v)", a1, a1.Expected)
	}
	if !strings.Contains(r.Attempts[0].Ended, "culprit rank 1") {
		t.Errorf("ended = %q", r.Attempts[0].Ended)
	}
	if !strings.HasPrefix(qa(r, "Resumed from?").A, "step 1000 — newest checkpoint ✓") {
		t.Errorf("resumed = %q", qa(r, "Resumed from?").A)
	}
}

// synthLog writes a trainer-style log: steps every 6 s (every 50 steps) from start.
func synthLog(start time.Time, steps int, extra ...string) string {
	var b strings.Builder
	t := start
	b.WriteString(fmt.Sprintf("%s [rank 0] no checkpoint found, starting from step 0\n", t.Format("15:04:05")))
	for i := 0; i < steps; i++ {
		b.WriteString(fmt.Sprintf("%s [rank 0] step %d loss 0.4 step_time 120 ms\n", t.Format("15:04:05"), i*50))
		t = t.Add(6 * time.Second)
	}
	for _, e := range extra {
		b.WriteString(e + "\n")
	}
	return b.String()
}

func parse(t *testing.T, name, text string) []*logs.Log {
	t.Helper()
	l, err := logs.Parse(name, strings.NewReader(text))
	if err != nil {
		t.Fatal(err)
	}
	return []*logs.Log{l}
}

func TestVerdicts(t *testing.T) {
	// Clock-only logs get Jan 1 of year 0; pin "now" on the same clock.
	day := time.Date(0, 1, 1, 0, 0, 0, 0, time.UTC)
	start := day.Add(10 * time.Hour)
	end := start.Add(19 * 6 * time.Second) // last of 20 steps
	cases := []struct {
		name, text string
		now        time.Time
		verdict    string
		sub        string
	}{
		{"progressing", synthLog(start, 20), end.Add(3 * time.Second), "progressing", "progressing: step 950"},
		{"stalled", synthLog(start, 20), end.Add(4 * time.Minute), "stalled", "no step for 4m00s, normally every 6.0s"},
		{"finished", synthLog(start, 20, end.Format("15:04:05")+" [rank 0] training finished"), end.Add(time.Hour), "finished", "finished at step 950"},
	}
	for _, c := range cases {
		r := Analyze(context.Background(), parse(t, c.name+".log", c.text), Options{Now: c.now})
		if r.Verdict != c.verdict || !strings.Contains(r.VerdictText, c.sub) {
			t.Errorf("%s: %s / %q", c.name, r.Verdict, r.VerdictText)
		}
	}
	// Slowed: the last intervals are 4x the normal ones.
	var b strings.Builder
	tt := start
	for i := 0; i < 20; i++ {
		if i > 0 && i < 17 {
			tt = tt.Add(6 * time.Second)
		} else if i >= 17 {
			tt = tt.Add(24 * time.Second)
		}
		b.WriteString(fmt.Sprintf("%s [rank 0] step %d loss 0.4\n", tt.Format("15:04:05"), i*50))
	}
	r := Analyze(context.Background(), parse(t, "slow.log", b.String()), Options{Now: tt.Add(time.Second)})
	if r.Verdict != "slowed" || !strings.Contains(r.VerdictText, "normally every 6.0s") {
		t.Errorf("slowed: %s / %q", r.Verdict, r.VerdictText)
	}
}

func TestCheckpointDirFlagsAnOlderResume(t *testing.T) {
	dir := t.TempDir()
	base := time.Date(2026, 11, 20, 7, 26, 0, 0, time.UTC)
	for i, step := range []int{1300, 1400, 1500} {
		for r := 0; r < 2; r++ {
			p := filepath.Join(dir, fmt.Sprintf("local%d", r), fmt.Sprintf("step-%08d.pt", step))
			os.MkdirAll(filepath.Dir(p), 0o755)
			os.WriteFile(p, []byte("x"), 0o644)
			mt := base.Add(time.Duration(i*12+r) * time.Second)
			os.Chtimes(p, mt, mt)
		}
	}
	os.WriteFile(filepath.Join(dir, "local0", "step-00001600.pt.tmp"), []byte("x"), 0o644)
	cks, err := DirCheckpoints(dir)
	if err != nil || len(cks) != 3 || cks[2].Step != 1500 || !cks[2].At.Equal(base.Add(25*time.Second)) {
		t.Fatalf("checkpoints = %+v %v", cks, err)
	}
	// A crash at 07:26:49, then a resume from 1400 although 1500 existed.
	log := `07:23:43 [rank 0] world=2 node=n attempt=0
07:23:43 [rank 0] no checkpoint found, starting from step 0
07:26:38 [rank 0] step 1450 loss 0.4 step_time 120 ms
07:26:44 [rank 0] step 1500 loss 0.4 step_time 120 ms
07:26:49 [rank 0] exiting with error: ValueError('boom')
E1120 07:26:50.529000 2294 torch/distributed/elastic/multiprocessing/api.py:1002] failed (exitcode: 1) local_rank: 0 (pid: 2365) of binary: python
07:26:52 [rank 0] world=2 node=n attempt=1
07:26:55 [rank 0] resumed from local checkpoint step 1400
07:26:55 [rank 0] step 1400 loss 0.4 step_time 120 ms
07:27:01 [rank 0] step 1450 loss 0.4 step_time 120 ms
`
	r := Analyze(context.Background(), parse(t, "20261120-x.log", log), Options{CkptDir: dir, Now: now})
	a := r.Attempts[len(r.Attempts)-1]
	if a.Expected == nil || a.Expected.Step != 1500 || *a.Redone != 100 {
		t.Fatalf("attempt = %+v", a)
	}
	q := qa(r, "Resumed from?")
	if q.Severity != report.Warn || !strings.Contains(q.A, "✗ step 1500 was the newest checkpoint") {
		t.Errorf("resumed = %+v", q)
	}
	sec := Section(r)
	found := false
	for _, f := range sec.Findings {
		if f.Severity == report.Warn && strings.Contains(f.Title, "resumed") && strings.Contains(f.Detail, "did not load the newest checkpoint") {
			found = true
		}
	}
	if !found {
		t.Errorf("findings = %+v", sec.Findings)
	}
}

func TestWaitFollowsTheLog(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "job.log")
	start := time.Date(2026, 11, 20, 10, 0, 0, 0, time.UTC)
	os.WriteFile(p, []byte(synthLog(start, 5)), 0o644) // steps 0..200
	ls, _ := logs.Read([]string{p}, nil)
	r := Analyze(context.Background(), ls, Options{Now: start.Add(30 * time.Second)})
	if from, _ := r.WaitStart(); from != 200 {
		t.Fatalf("wait start = %d", from)
	}
	go func() {
		f, _ := os.OpenFile(p, os.O_APPEND|os.O_WRONLY, 0)
		defer f.Close()
		for _, s := range []int{250, 300} {
			time.Sleep(60 * time.Millisecond)
			fmt.Fprintf(f, "10:00:%02d [rank 0] step %d loss 0.4\n", s/10, s)
		}
	}()
	res := Wait(context.Background(), r, nil, 3*time.Second, 20*time.Millisecond)
	if !res.OK || res.Reached != 300 || res.Target != 300 || !strings.HasPrefix(res.Text, "progressing again: step 200 → 300 in") {
		t.Errorf("wait = %+v", res)
	}
	res = Wait(context.Background(), r, nil, 100*time.Millisecond, 20*time.Millisecond)
	if res.OK || !strings.Contains(res.Text, "no step past 300") && !strings.Contains(res.Text, "not progressing") {
		t.Errorf("timeout wait = %+v", res)
	}
}

func TestProbeSkipsWithoutLogs(t *testing.T) {
	old := DiscoverLogs
	DiscoverLogs = func(context.Context) []string { return nil }
	defer func() { DiscoverLogs = old }()
	if s := Probe(context.Background(), nil); s.Skipped == "" {
		t.Errorf("probe = %+v", s)
	}
}
