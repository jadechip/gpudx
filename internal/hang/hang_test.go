package hang

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/jadechip/gpudx/internal/insight"
)

var (
	frDir  = filepath.Join("..", "..", "testdata", "vast-a100x2", "fr")
	logF   = filepath.Join("..", "..", "testdata", "vast-a100x2", "logs", "hang-timeout-restarts.log")
	hangFx = filepath.Join("..", "..", "testdata", "synthetic", "vast-hang")
)

// The real hang: rank 1 stuck in its data loader (GPU idle), rank 0 spinning in #757.
func TestFusedVerdictRealHang(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", hangFx)
	rep, err := Build(context.Background(), Inputs{FRPaths: []string{frDir}, LogPaths: []string{logF}, Live: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(rep.Classes) != 2 {
		t.Fatalf("want 2 classes, got %d", len(rep.Classes))
	}
	a, b := rep.Classes[0], rep.Classes[1]
	if a.Rep.Role != "culprit" || len(a.Ranks) != 1 || a.Ranks[0] != 1 {
		t.Fatalf("class A should be culprit rank 1, got %+v", a)
	}
	if a.Rep.GPU == nil || a.Rep.GPU.Index != 1 || a.Rep.GPU.Verdict.Activity != insight.Idle || a.Rep.MapSource != "logs" {
		t.Fatalf("culprit should map (via logs) to idle GPU 1, got %+v map=%s", a.Rep.GPU, a.Rep.MapSource)
	}
	if a.Verdict != "CULPRIT, CPU side" {
		t.Fatalf("verdict = %q", a.Verdict)
	}
	if b.Rep.Role != "victim" || b.Rep.GPU == nil || b.Rep.GPU.Verdict.Activity != insight.Spin {
		t.Fatalf("class B should be a spinning victim, got %+v", b)
	}
	if b.Rep.InFlight == nil || b.Rep.InFlight.Seq != 757 || b.Rep.Queued != 2 {
		t.Fatalf("victim should be in #757 with 2 queued, got %+v", b.Rep)
	}
	var agree, blamed bool
	for _, f := range rep.Findings {
		agree = agree || f.Text == "Logs agree: the NCCL desync report also names rank 1"
		blamed = blamed || (len(f.Text) > 30 && f.Text[:30] == "torchrun's Root Cause names ra")
	}
	if !agree || !blamed {
		t.Fatalf("missing cross-check findings: %+v", rep.Findings)
	}
}

// Without logs, ranks are mapped to local GPUs by index and marked as assumed.
func TestAssumedMappingWithoutLogs(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", hangFx)
	rep, err := Build(context.Background(), Inputs{FRPaths: []string{frDir}, Live: true})
	if err != nil {
		t.Fatal(err)
	}
	if rep.Classes[0].Rep.MapSource != "assumed" || rep.Classes[0].Rep.GPU.Index != 1 {
		t.Fatalf("want assumed mapping of rank 1 to GPU 1, got %+v", rep.Classes[0].Rep)
	}
}

func TestNoLiveData(t *testing.T) {
	rep, err := Build(context.Background(), Inputs{FRPaths: []string{frDir}, LogPaths: []string{logF}})
	if err != nil {
		t.Fatal(err)
	}
	if rep.Classes[0].Verdict != "CULPRIT" || rep.Classes[0].Rep.GPU != nil {
		t.Fatalf("without GPU data the verdict is plain CULPRIT, got %+v", rep.Classes[0])
	}
}

func TestNothingToAnalyse(t *testing.T) {
	if _, err := Build(context.Background(), Inputs{}); err == nil {
		t.Fatal("expected an error with no inputs")
	}
}

func TestNormBus(t *testing.T) {
	if normBus("00000000:51:00.0") != normBus("51000") || normBus("0000:57:00.0") != "57000" {
		t.Fatalf("bus ids should normalise alike: %q %q", normBus("00000000:51:00.0"), normBus("0000:57:00.0"))
	}
}

func TestIsFR(t *testing.T) {
	if !isFR(frDir) || isFR(logF) {
		t.Fatal("isFR should accept the dump dir and reject the log")
	}
}
