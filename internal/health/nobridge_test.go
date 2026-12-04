package health

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jadechip/gpudx/internal/ui"
)

// A100 PCIe cards without an NVLink bridge: DCGM reports all 12 unused links of every GPU
// as "currently down" (Failure). That is not a fault and must not say RESET GPU.
func TestNoNVLinkBridgeIsNotAFault(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", "../../testdata/vast-a100x4/idle")
	in, err := Collect(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	r := Evaluate(in)
	if len(r.GPUs) != 4 || r.Verdict != OK {
		t.Fatalf("verdict %v for %d GPUs", r.Verdict, len(r.GPUs))
	}
	for _, g := range r.GPUs {
		if g.DCGM.Text != "ok (no NVLink)" || g.DCGM.Level != ui.Info || g.DCGM.Verdict != OK {
			t.Errorf("GPU %d dcgm = %+v", g.Index, g.DCGM)
		}
	}
	if len(r.Notes) != 1 || !strings.HasPrefix(r.Notes[0], "GPU 0-3: no active NVLink") || !strings.Contains(r.Notes[0], "12 unused NVLink links") {
		t.Errorf("notes = %q", r.Notes)
	}
	var buf bytes.Buffer
	old := ui.Out
	ui.Out = &buf
	defer func() { ui.Out = old }()
	Render(r)
	if out := buf.String(); strings.Contains(out, "RESET") || !strings.Contains(out, "All 4 GPUs healthy") {
		t.Fatalf("render:\n%s", out)
	}
}

// The same DCGM report on SXM modules (NVLink boards) stays a failure, but in one short line.
func TestNVLinkDownOnSXMStaysAFault(t *testing.T) {
	dir := t.TempDir()
	src := "../../testdata/vast-a100x4/idle"
	ents, _ := os.ReadDir(src)
	for _, e := range ents {
		if e.IsDir() {
			continue
		}
		b, _ := os.ReadFile(filepath.Join(src, e.Name()))
		b = bytes.ReplaceAll(b, []byte("A100-PCIE-40GB"), []byte("A100-SXM4-40GB"))
		_ = os.WriteFile(filepath.Join(dir, e.Name()), b, 0o644)
	}
	t.Setenv("GPUDX_FIXTURES", dir)
	in, err := Collect(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	r := Evaluate(in)
	g := r.GPUs[0]
	if g.Verdict != ResetGPU || g.DCGM.Text != "failure (NVLINK)" {
		t.Fatalf("SXM gpu0 = %+v", g.DCGM)
	}
	if !strings.Contains(g.Reasons[0], "NVLink links 0-11 down") || len(g.Reasons[0]) > 200 {
		t.Errorf("reason = %q (%d chars)", g.Reasons[0], len(g.Reasons[0]))
	}
}
