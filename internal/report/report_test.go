package report

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
	"time"
)

func sample() *Doc {
	d := New("Why is GPU communication slow?")
	d.Subtitle = "node1 · 4× A100-PCIE-40GB"
	d.QA = []QA{{Q: "Bottleneck?", A: "NCCL chose shared memory, not P2P", Severity: Bad}}
	s := &Section{ID: "bench", Title: "NCCL all_reduce"}
	s.Add(Finding{
		Severity: Bad, Area: "nccl", Title: "busbw 4.2 GB/s is 13% of PCIe <x16>",
		Evidence:    []Evidence{{Source: "all_reduce_perf -b 8M -e 1G -f 2 -g 4", At: time.Date(2026, 11, 20, 10, 41, 0, 0, time.UTC), Measured: "4.2 GB/s", Expected: "≈31.5 GB/s"}},
		Next:        []Step{{Text: "let NCCL use P2P across host bridges", Cmd: "export NCCL_P2P_LEVEL=SYS", Changes: true}},
		Preliminary: true,
	})
	s.Add(Finding{Severity: Info, Title: "4 GPUs on one NUMA node"})
	t := NewTable("SIZE", "BUSBW")
	t.Row("8 MiB", "4.2")
	t.RowCells(C(Bad, "1 GiB"), Cell{Text: "a|b"})
	s.AddTable(t)
	s.Source("nvidia-smi topo -m", "nvidia-smi topo -m")
	d.Add(s, nil, &Section{ID: "skip", Title: "Network", Skipped: "single node"})
	return d
}

func TestRenderAllFormats(t *testing.T) {
	d := sample()
	for _, f := range []string{"text", "md", "html", "json"} {
		var b bytes.Buffer
		if err := d.Render(f, &b); err != nil {
			t.Fatalf("%s: %v", f, err)
		}
		out := b.String()
		if !strings.Contains(out, "13%") {
			t.Errorf("%s: missing finding title:\n%s", f, out)
		}
		switch f {
		case "html":
			if !strings.Contains(out, "&lt;x16&gt;") || !strings.Contains(out, "makes changes") {
				t.Errorf("html not escaped or missing step marker")
			}
		case "md":
			if !strings.Contains(out, `a\|b`) || !strings.Contains(out, "(makes changes)") || !strings.Contains(out, "_Skipped: single node_") {
				t.Errorf("markdown table/step/skip wrong:\n%s", out)
			}
		case "json":
			var v map[string]any
			if err := json.Unmarshal(b.Bytes(), &v); err != nil {
				t.Fatalf("json: %v", err)
			}
		}
	}
	if len(d.Sections) != 2 {
		t.Errorf("nil section should be skipped, got %d", len(d.Sections))
	}
	if d.ExitCode() != 2 || d.Worst() != Bad {
		t.Errorf("worst = %v", d.Worst())
	}
	if got := d.Sections[0].Sources; len(got) != 1 {
		t.Errorf("sources not deduplicated: %v", got)
	}
}

func TestFindingsSortedAndSteps(t *testing.T) {
	d := New("x")
	d.Add(&Section{Findings: []Finding{{Severity: Info, Title: "a"}, {Severity: Bad, Title: "b", Next: []Step{{Text: "s"}}}, {Severity: Warn, Title: "c", Next: []Step{{Text: "s"}}}}})
	fs := d.Findings()
	if fs[0].Title != "b" || fs[1].Title != "c" || fs[2].Title != "a" {
		t.Errorf("order: %v", fs)
	}
	if len(d.Steps()) != 1 {
		t.Errorf("steps not deduplicated")
	}
}
