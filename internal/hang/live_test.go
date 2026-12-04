package hang

import (
	"bytes"
	"context"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jadechip/gpudx/internal/job"
)

var a100x4 = filepath.Join("..", "..", "testdata", "vast-a100x4")

// liveReport replays a job recorded live on 4x A100 during a drill.
func liveReport(t *testing.T, drill string) *Report {
	t.Helper()
	t.Setenv("GPUDX_FIXTURES", filepath.Join(a100x4, drill))
	j, err := job.Discover(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	rep, err := Build(context.Background(), LiveInputs(j, Inputs{}))
	if err != nil {
		t.Fatal(err)
	}
	return rep
}

func qa(t *testing.T, rep *Report) map[string]string {
	t.Helper()
	if len(rep.QA) != 5 {
		t.Fatalf("want 5 questions, got %+v", rep.QA)
	}
	m := map[string]string{}
	for i, q := range rep.QA {
		if want := []string{"Stuck?", "Who?", "Where?", "Sick?", "Back?"}[i]; q.Q != want {
			t.Fatalf("question %d = %q, want %q", i, q.Q, want)
		}
		m[q.Q] = q.A
	}
	return m
}

func must(t *testing.T, got, want string) {
	t.Helper()
	if !strings.Contains(got, want) {
		t.Errorf("%q\n  does not contain %q", got, want)
	}
}

// Rank 2 frozen by SIGSTOP at step 200 (PG timeout 600 s).
func TestLiveSigstop(t *testing.T) {
	rep := liveReport(t, "live-sigstop")
	a := qa(t, rep)
	must(t, a["Stuck?"], "yes: no step for 1m01s (normally every 6.0 s); last step 199 at 11:25:01")
	must(t, a["Who?"], "rank 2 (PID 15627, GPU 2): process stopped (state T); ranks 0-1,3 waiting in all-reduce")
	must(t, a["Where?"], "stopped by a signal")
	must(t, a["Sick?"], "no: no Xid, ECC, row-remap or DCGM health problem on GPUs 0-3: don't drain the node")
	must(t, a["Back?"], "kill -CONT 15627")
	must(t, a["Back?"], "aborts the waiting ranks at ≈11:35:01")
	must(t, a["Back?"], "(restart 1 of 3) from checkpoint step 200")
	must(t, a["Back?"], "gpudx progress --wait")
	c := rep.Classes[0]
	if c.Verdict != "CULPRIT, stopped" || len(c.Ranks) != 1 || c.Ranks[0] != 2 || c.Rep.State != "T" {
		t.Errorf("class A = %+v", c)
	}
	if v := rep.Classes[1]; v.Verdict != "victim, spinning" || len(v.Ranks) != 3 {
		t.Errorf("class B = %+v", v)
	}
	d := Doc(rep)
	out := d.String()
	for _, want := range []string{"Stuck?", "STATE", "CPU", "T stopped", "CULPRIT, stopped", "gpudx hang --resume"} {
		must(t, out, want)
	}
	changes := false
	for _, st := range d.Steps() {
		changes = changes || (st.Cmd == "gpudx hang --resume" && st.Changes)
	}
	if !changes {
		t.Errorf("--resume must be marked as changing the job: %+v", d.Steps())
	}
	var md bytes.Buffer
	if err := d.Render("md", &md); err != nil || !strings.Contains(md.String(), "Who?") {
		t.Errorf("markdown: %v", err)
	}
}

// Rank 2 blocked forever in its data loader (time.sleep), GPU idle.
func TestLiveDataloader(t *testing.T) {
	rep := liveReport(t, "live-hang_dataloader")
	a := qa(t, rep)
	must(t, a["Who?"], "rank 2 (PID 16867, GPU 2)")
	must(t, a["Where?"], "CPU side: GPU 2 idle")
	must(t, a["Where?"], "hrtimer_nanosleep (sleeping, e.g. time.sleep)")
	must(t, a["Back?"], "no safe in-place fix")
	if rep.Classes[0].Verdict != "CULPRIT, CPU side" {
		t.Errorf("class A = %+v", rep.Classes[0])
	}
	// --stacks (replayed: the recorded faulthandler dumps, no signal) puts the stack in Where?.
	s, acts := Stacks(context.Background(), rep)
	if len(s.Tables) != 1 || len(acts) != 4 || !strings.Contains(acts[0].What, "replayed: no signal sent") {
		t.Fatalf("stacks section=%+v actions=%+v", s, acts)
	}
	if !strings.Contains(s.Findings[0].Title, "rank 2's main thread is somewhere else: get_batch (trainer.py:166)") {
		t.Errorf("stacks finding = %+v", s.Findings)
	}
	must(t, qWhere(rep).A, "stack: get_batch (trainer.py:166)")
}

// Rank 1 issued an extra all_reduce: live, every rank spins in a collective, so gpudx
// must not call it a fabric problem; it says desync or fabric, and where the FR dumps go.
func TestLiveMismatchIsNotBlamedOnTheFabric(t *testing.T) {
	rep := liveReport(t, "live-mismatch_collective")
	a := qa(t, rep)
	must(t, a["Who?"], "nobody stands out")
	must(t, a["Where?"], "a mismatched collective (desync) or the fabric")
	must(t, a["Where?"], "/tmp/gpudx-test/lab/state/fr/nccl_trace_rank_*")
	if strings.HasPrefix(a["Where?"], "fabric") {
		t.Errorf("Where? = %q", a["Where?"])
	}
}

func TestResumeInReplaySendsNothing(t *testing.T) {
	rep := liveReport(t, "live-sigstop")
	var out bytes.Buffer
	acts := Resume(context.Background(), rep, ResumeOptions{Yes: true, Out: &out})
	if len(acts) != 1 || acts[0].What != "resume (replay)" || acts[0].Cmd != "kill -CONT 15627" {
		t.Fatalf("actions = %+v", acts)
	}
	must(t, out.String(), "rank 2 (PID 15627): kill -CONT 15627")
	// Nothing stopped: nothing to do.
	rep2 := liveReport(t, "live-hang_dataloader")
	if acts := Resume(context.Background(), rep2, ResumeOptions{Yes: true, Out: &out}); len(acts) != 1 || !strings.Contains(acts[0].Result, "no rank is stopped") {
		t.Errorf("actions = %+v", acts)
	}
}

func TestProbe(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", filepath.Join(a100x4, "live-sigstop"))
	s := Probe(context.Background(), Inputs{NoHealth: true})
	if s.Skipped != "" || len(s.QA) != 5 || len(s.Tables) == 0 {
		t.Fatalf("section = %+v", s)
	}
	t.Setenv("GPUDX_FIXTURES", filepath.Join(a100x4, "idle"))
	if s := Probe(context.Background(), Inputs{}); s.Skipped == "" {
		t.Errorf("no job on the idle box: want Skipped, got %+v", s)
	}
}

// Files mode on a box whose GPUs are idle because the job ended: don't fuse them.
func TestFilesModeIgnoresGPUsOfAFinishedJob(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", filepath.Join(a100x4, "idle"))
	rep, err := Build(context.Background(), Inputs{FRPaths: []string{frDir}, LogPaths: []string{logF}, Live: true})
	if err != nil {
		t.Fatal(err)
	}
	if rep.JobAlive == nil || *rep.JobAlive || len(rep.GPUs) != 0 || rep.Classes[0].Rep.GPU != nil {
		t.Fatalf("alive=%v gpus=%d", rep.JobAlive, len(rep.GPUs))
	}
	if rep.Classes[0].Verdict != "CULPRIT" {
		t.Errorf("verdict = %q (no GPU evidence, so no 'CPU side')", rep.Classes[0].Verdict)
	}
	found := false
	for _, n := range rep.Notes {
		found = found || strings.Contains(n, "job not running anymore: current GPU state not used")
	}
	if !found {
		t.Errorf("notes = %v", rep.Notes)
	}
}

// The real mismatch_collective dumps: rank 1 desynced, not "ranks 0,2,3 never joined".
func TestFilesModeMismatchNamesRank1(t *testing.T) {
	rep, err := Build(context.Background(), Inputs{
		FRPaths:  []string{filepath.Join(a100x4, "fr-mismatch")},
		LogPaths: []string{filepath.Join(a100x4, "logs", "20261120-102041-drill.log")},
	})
	if err != nil {
		t.Fatal(err)
	}
	a := rep.Classes[0]
	if a.Rep.Role != "culprit" || len(a.Ranks) != 1 || a.Ranks[0] != 1 || a.Verdict != "CULPRIT, desync" {
		t.Fatalf("class A = %+v", a)
	}
	must(t, rep.Findings[0].Text, "Culprit: rank 1 desynced at collective #3157: called all_reduce of 7 elems (28 B), the others all_reduce of 1,049,600 elems (4.0 MiB)")
	for _, f := range rep.Findings {
		if strings.Contains(f.Text, "never joined") {
			t.Errorf("backwards finding: %q", f.Text)
		}
	}
}
