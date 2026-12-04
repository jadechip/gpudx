package health

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/ui"
)

func TestSickNodeVerdicts(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", "../../testdata/synthetic/sick-node")
	in, err := Collect(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	r := Evaluate(in)
	want := map[int]Verdict{0: ResetGPU, 1: RMA, 2: DrainNode, 3: ResetGPU}
	if len(r.GPUs) != 4 {
		t.Fatalf("gpus = %d", len(r.GPUs))
	}
	for _, g := range r.GPUs {
		if g.Verdict != want[g.Index] {
			t.Errorf("GPU %d verdict = %v, want %v (reasons %q)", g.Index, g.Verdict, want[g.Index], g.Reasons)
		}
	}
	g0, g1, g2, g3 := r.GPUs[0], r.GPUs[1], r.GPUs[2], r.GPUs[3]
	if g0.ECC.Text != "2 DBE" || g0.Remap.Text != "pending" || g0.DCGM.Level != ui.Bad || g0.Xid.Text != "48, 63" {
		t.Errorf("gpu0 cells: ecc=%q remap=%q dcgm=%v xid=%q", g0.ECC.Text, g0.Remap.Text, g0.DCGM.Level, g0.Xid.Text)
	}
	if g0.NVLink.Level != ui.Warn || !strings.Contains(g0.NVLink.Text, "CRC 41") {
		t.Errorf("gpu0 nvlink = %+v", g0.NVLink)
	}
	if g1.Remap.Verdict != RMA || g1.DCGM.Text != "healthy" || g1.PCIe.Verdict != OK {
		t.Errorf("gpu1: remap=%+v dcgm=%+v pcie=%+v (idle GPU, low PCIe gen is power saving)", g1.Remap, g1.DCGM, g1.PCIe)
	}
	if g2.PCIe.Verdict != DrainNode || g2.PCIe.Text != "Gen3 x8/x16" || g2.Xid.Verdict != DrainNode {
		t.Errorf("gpu2: pcie=%+v xid=%+v", g2.PCIe, g2.Xid)
	}
	if g3.NVLink.Text != "10/12 up" || g3.NVLink.Verdict != ResetGPU || g3.Throttle.Text != "HW thermal" {
		t.Errorf("gpu3: nvlink=%+v throttle=%+v", g3.NVLink, g3.Throttle)
	}
	if r.Verdict != RMA {
		t.Errorf("node verdict = %v", r.Verdict)
	}
	var buf bytes.Buffer
	old := ui.Out
	ui.Out = &buf
	defer func() { ui.Out = old }()
	Render(r)
	if !strings.Contains(buf.String(), "DRAIN NODE") || !strings.Contains(buf.String(), "RMA") {
		t.Fatalf("render:\n%s", buf.String())
	}
}

func TestNVLinkParsersVast(t *testing.T) {
	s, _ := os.ReadFile("../../testdata/vast-a100x2/nvidia-smi__nvlink_-s.txt")
	e, _ := os.ReadFile("../../testdata/vast-a100x2/nvidia-smi__nvlink_-e.txt")
	gpus := ParseNVLinkErrors(string(e), ParseNVLinkStatus(string(s)))
	if len(gpus) != 2 {
		t.Fatalf("gpus = %d", len(gpus))
	}
	g := gpus[1]
	if g.GPU != 1 || g.UUID != "GPU-6161e0f3-67ae-555b-f069-dbe4b0f787e2" || g.ActiveCount() != 12 || g.Bandwidth() != 300 || g.TotalErrors() != 0 {
		t.Fatalf("gpu1 = %+v", g)
	}
	if g.Errors["CRC"] != 0 || len(g.Errors) != 3 {
		t.Fatalf("errors = %v", g.Errors)
	}
}

func TestNoNVLink(t *testing.T) {
	if HasNVLink(ParseNVLinkStatus("GPU 0: NVIDIA L4 (UUID: GPU-x)\n")) {
		t.Fatal("PCIe GPU should have no NVLink")
	}
}

// fixtures builds a replay directory from command -> output.
func fixtures(t *testing.T, m map[string][2]string) string {
	t.Helper()
	dir := t.TempDir()
	for cmd, v := range m {
		f := strings.Fields(cmd)
		p := filepath.Join(dir, runx.FixtureName(f[0], f[1:]))
		if err := os.WriteFile(p, []byte(v[0]), 0o644); err != nil {
			t.Fatal(err)
		}
		if v[1] != "" {
			if err := os.WriteFile(p+".meta", []byte(v[1]), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	return dir
}

func TestQueryDropsUnknownFields(t *testing.T) {
	dir := fixtures(t, map[string][2]string{
		"nvidia-smi --query-gpu=index,clocks_event_reasons.active,temperature.gpu --format=csv,noheader,nounits": {
			"Field \"clocks_event_reasons.active\" is not a valid field to query.\n", "exit=2\n"},
		"nvidia-smi --query-gpu=index,temperature.gpu --format=csv,noheader,nounits": {"0, 41\n1, [N/A]\n", ""},
	})
	t.Setenv("GPUDX_FIXTURES", dir)
	rows, dropped, err := QueryGPU(context.Background(), "index", "clocks_event_reasons.active", "temperature.gpu")
	if err != nil {
		t.Fatal(err)
	}
	if len(dropped) != 1 || dropped[0] != "clocks_event_reasons.active" {
		t.Fatalf("dropped = %v", dropped)
	}
	if v, ok := rows[0].Int("temperature.gpu"); !ok || v != 41 {
		t.Fatalf("row0 = %v", rows[0])
	}
	if rows[1].Has("temperature.gpu") {
		t.Fatalf("[N/A] should be empty: %v", rows[1])
	}
}

func TestCellsHealthyAndEdgeCases(t *testing.T) {
	ok := Row{"index": "0", "ecc.mode.current": "Enabled", "ecc.errors.uncorrected.volatile.total": "0",
		"ecc.errors.uncorrected.aggregate.total": "0", "ecc.errors.corrected.volatile.total": "0",
		"remapped_rows.pending": "No", "remapped_rows.failure": "No", "remapped_rows.correctable": "0", "remapped_rows.uncorrectable": "0",
		"clocks_event_reasons.active": "0x0000000000000004", "pcie.link.gen.current": "4", "pcie.link.gen.max": "4",
		"pcie.link.width.current": "16", "pcie.link.width.max": "16", "utilization.gpu": "100"}
	if c := eccCell(ok); c.Verdict != OK || c.Text != "0" {
		t.Errorf("ecc = %+v", c)
	}
	if c := remapCell(ok); c.Verdict != OK {
		t.Errorf("remap = %+v", c)
	}
	if c := throttleCell(ok); c.Text != "power cap" || c.Verdict != OK {
		t.Errorf("throttle = %+v", c)
	}
	if c := pcieCell(ok, nil, 0); c.Text != "Gen4 x16" || c.Verdict != OK {
		t.Errorf("pcie = %+v", c)
	}
	// busy GPU on Gen3 of Gen4: monitor
	busy := Row{"pcie.link.gen.current": "3", "pcie.link.gen.max": "4", "pcie.link.width.current": "16", "pcie.link.width.max": "16", "utilization.gpu": "97"}
	if c := pcieCell(busy, nil, 0); c.Verdict != Monitor {
		t.Errorf("busy gen3 = %+v", c)
	}
	// pre-A100: retired pages
	old := Row{"retired_pages.sbe": "40", "retired_pages.dbe": "25", "retired_pages.pending": "No"}
	if c := remapCell(old); c.Verdict != RMA {
		t.Errorf("65 retired pages = %+v", c)
	}
	if c := eccCell(Row{"ecc.mode.current": "Disabled"}); c.Verdict != Monitor {
		t.Errorf("ecc off = %+v", c)
	}
	if c := eccCell(Row{}); c.Level != ui.Unknown {
		t.Errorf("no counters = %+v", c)
	}
}

func TestHealthyNode(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", "../../testdata/synthetic/healthy-a100x2")
	in, err := Collect(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	r := Evaluate(in)
	if len(r.GPUs) != 2 || r.Verdict != OK {
		t.Fatalf("verdict = %v, gpus = %d", r.Verdict, len(r.GPUs))
	}
	for _, g := range r.GPUs {
		if g.Xid.Text != "none (DCGM)" || g.NVLink.Text != "12/12 up" || g.PCIe.Text != "Gen4 x16" || g.DCGM.Text != "healthy" {
			t.Errorf("GPU %d cells: xid=%q nvlink=%q pcie=%q dcgm=%q", g.Index, g.Xid.Text, g.NVLink.Text, g.PCIe.Text, g.DCGM.Text)
		}
	}
	for _, s := range r.Sources {
		if s.Name == "kernel log" && (s.OK || !strings.Contains(s.Detail, "DCGM's last-Xid")) {
			t.Errorf("kernel log source = %+v", s)
		}
	}
}
