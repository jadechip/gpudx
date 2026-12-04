package logs

import (
	"strings"
	"testing"

	"github.com/jadechip/gpudx/internal/ui"
)

const fx4 = "../../testdata/vast-a100x4/logs/"

// The 09:47 drill: rank 3 stopped inside collective #3939; the desync report only says
// "[3] joined but didn't finish collective #3939".
func TestDesyncJoinedButDidNotFinishNamesCulprit(t *testing.T) {
	run := Analyze(mustRead(t, fx4+"20261120-094429-drill.log")).Runs[0]
	if run.Culprit == nil || *run.Culprit != 3 {
		t.Fatalf("culprit = %v, findings %+v", run.Culprit, run.Findings)
	}
	if !hasFinding(run, ui.Bad, "Culprit: rank 3 joined #3939 but never finished it (the desync report names it); the ranks the watchdog fired on are victims") {
		t.Errorf("findings = %+v", run.Findings)
	}
	if !hasFinding(run, ui.Bad, "the watchdog fired on ranks 0-2") {
		t.Errorf("victims not named: %+v", run.Findings)
	}
	if !hasFinding(run, ui.Warn, "torchrun blamed rank 2 (SIGABRT)") || !hasFinding(run, ui.Warn, "that is the victim") {
		t.Errorf("blamed rank should be a victim: %+v", run.Findings)
	}
}

// The 10:22 drill: rank 1 issued an extra 7-element all_reduce; the watchdog fired on all
// ranks at #3157 with different sizes, and the desync report blames the waiting ranks.
func TestCollectiveMismatchNamesOddRankOut(t *testing.T) {
	run := Analyze(mustRead(t, fx4+"20261120-102041-drill.log")).Runs[0]
	if run.Culprit == nil || *run.Culprit != 1 {
		t.Fatalf("culprit = %v, findings %+v", run.Culprit, run.Findings)
	}
	want := "Collective mismatch at #3157: rank 1 ran ALLREDUCE of 7 elements, ranks 0,2-3 ran 1,049,600 elements → rank 1 took a different code path (culprit)"
	if run.Findings[0].Level != ui.Bad || run.Findings[0].Text != want {
		t.Errorf("first finding = %q, want %q", run.Findings[0].Text, want)
	}
	if !hasFinding(run, ui.Warn, "torchrun blamed rank 0 (SIGABRT)") {
		t.Errorf("findings = %+v", run.Findings)
	}
}

func TestMismatchNeedsAnOddRankOut(t *testing.T) {
	ev := func(rank int, numel int64) Event {
		return Event{Kind: KindTimeout, Rank: rank, Seq: 9, Op: "ALLREDUCE", Numel: numel}
	}
	if m := findMismatch([]Event{ev(0, 10), ev(1, 10), ev(2, 10)}); m != nil {
		t.Errorf("same sizes: %+v", m)
	}
	m := findMismatch([]Event{ev(0, 10), ev(1, 10), ev(2, 7), ev(3, 7)})
	if m == nil || m.culprit != -1 || !strings.HasPrefix(m.text(), "Collective mismatch at #9") || strings.Contains(m.text(), "culprit") {
		t.Errorf("2 vs 2: %+v %q", m, m.text())
	}
	if m := findMismatch([]Event{ev(0, 0), ev(1, 10)}); m != nil {
		t.Errorf("an unlogged size is not a mismatch: %+v", m)
	}
}

// On a PCIe-only node the SHM hint must not suggest NVLink.
func TestSHMHintIsNeutral(t *testing.T) {
	run := Analyze(mustRead(t, fx4+"20261120-072337-drill.log")).Runs[0]
	for _, f := range run.Findings {
		if strings.Contains(f.Hint, "NVLink") {
			t.Errorf("hint mentions NVLink: %q", f.Hint)
		}
	}
	if !strings.Contains(run.Transport.Findings[0].Hint, "gpudx comm") {
		t.Errorf("transport hint = %q", run.Transport.Findings[0].Hint)
	}
}

// A crash fault announces itself in the exception text; that is an exception (with its
// message), not three separate FAULT events.
func TestFaultInsideExceptionIsAnException(t *testing.T) {
	log := `11:32:53 [rank 1] step 250 loss 0.4 step_time 120 ms
11:32:58 [rank 1] exiting with error: RuntimeError('FAULT crash at step 300: simulated application error')
[rank1]: Traceback (most recent call last):
[rank1]:   File "/workspace/gpu-lab/trainer.py", line 276, in main
[rank1]:     raise RuntimeError(f"FAULT crash at step {step}: simulated application error")
[rank1]: RuntimeError: FAULT crash at step 300: simulated application error
11:32:58 [rank 2] FAULT sigstop at step 300: freezing this process
`
	l, err := Parse("crash.log", strings.NewReader(log))
	if err != nil {
		t.Fatal(err)
	}
	run := Analyze([]*Log{l}).Runs[0]
	ex, fa := events(run, KindException), events(run, KindFault)
	if len(ex) != 1 || ex[0].Rank != 1 || !strings.Contains(ex[0].Detail, "FAULT crash at step 300") {
		t.Errorf("exceptions = %+v", ex)
	}
	if len(fa) != 1 || fa[0].Rank != 2 {
		t.Errorf("faults = %+v", fa)
	}
	if !strings.HasPrefix(run.Attempts[0].Outcome, "exception on rank 1: RuntimeError('FAULT crash") {
		t.Errorf("outcome = %q", run.Attempts[0].Outcome)
	}
}
