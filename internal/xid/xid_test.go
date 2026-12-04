package xid

import (
	"bytes"
	"context"
	"strings"
	"testing"

	"github.com/jadechip/gpudx/internal/ui"
)

func TestKnowledgeBaseCoversDocumentedCodes(t *testing.T) {
	for _, c := range []int{13, 31, 32, 38, 43, 45, 48, 61, 62, 63, 64, 68, 69, 74, 79, 92, 94, 95, 109, 119, 120, 121, 122, 123, 140, 143, 144, 145, 146, 147, 148, 149, 150, 154} {
		e, ok := Lookup(c)
		if !ok {
			t.Errorf("Xid %d missing", c)
			continue
		}
		if e.Name == "" || e.Meaning == "" || e.Advice == "" || len(e.Causes) == 0 {
			t.Errorf("Xid %d incomplete: %+v", c, e)
		}
	}
	all := All()
	for i := 1; i < len(all); i++ {
		if all[i-1].Code >= all[i].Code {
			t.Fatalf("All() not sorted/unique at %d", all[i].Code)
		}
	}
	if Get(79).Action != DrainNode || Get(48).Action != ResetGPU || Get(64).Action != RMA || Get(45).Action != Ignore {
		t.Fatal("unexpected actions for 79/48/64/45")
	}
	if u := Get(9999); !u.Uncertain || u.Action != Monitor {
		t.Fatalf("unknown = %+v", u)
	}
}

func TestActionFor154(t *testing.T) {
	cases := map[string]Action{
		"GPU recovery action changed from 0x0 (None) to 0x2 (Node Reboot Required)": DrainNode,
		"GPU recovery action changed from 0x0 (None) to 0x1 (GPU Reset Required)":   ResetGPU,
		"": ResetGPU,
	}
	for d, want := range cases {
		if got := ActionFor(154, d); got != want {
			t.Errorf("ActionFor(154, %q) = %v, want %v", d, got, want)
		}
	}
}

func TestParseFormats(t *testing.T) {
	text := strings.Join([]string{
		"[ 1234.567890] NVRM: Xid (PCI:0000:51:00): 79, pid=1234, name=python, GPU has fallen off the bus.",
		"[Thu Nov 19 07:12:03 2026] NVRM: Xid (PCI:0000:57:00): 48, pid=4242, name=pt_main_thread, An uncorrectable double bit error (DBE) has been detected on GPU in the framebuffer at partition 6, subpartition 0.",
		"2026-11-19T07:31:09+0000 node7 kernel: NVRM: Xid (PCI:0000:57:00): 74, pid=4243, name=python, NVLink: fatal error detected on link 3(0x0, 0x0, 0x10000, 0x0, 0x0, 0x0, 0x0)",
		"Nov 19 07:44:51 node7 kernel: [98765.4] NVRM: Xid (0000:03:00): 31, Ch 00000010, engmask 00000101, intr 10000000",
		"Nov 19 07:44:52 node7 kernel: NVRM: Xid (PCI:0000:51:00): 79, pid='<unknown>', name=<unknown>, GPU has fallen off the bus.",
		"unrelated line",
	}, "\n")
	evs := Parse(text, "test")
	if len(evs) != 5 {
		t.Fatalf("got %d events: %+v", len(evs), evs)
	}
	e := evs[0]
	if e.Code != 79 || e.PCI != "0000:51:00" || e.PID != 1234 || e.Process != "python" || e.Time != "1234.567890" || e.Detail != "GPU has fallen off the bus." {
		t.Fatalf("event 0 = %+v", e)
	}
	if evs[1].Time != "Thu Nov 19 07:12:03 2026" || evs[1].Process != "pt_main_thread" {
		t.Fatalf("event 1 = %+v", evs[1])
	}
	if evs[2].Time != "2026-11-19T07:31:09+0000" || !strings.HasPrefix(evs[2].Detail, "NVLink: fatal error detected on link 3") {
		t.Fatalf("event 2 = %+v", evs[2])
	}
	if evs[3].PCI != "0000:03:00" || evs[3].Code != 31 || evs[3].Time != "Nov 19 07:44:51" || evs[3].PID != 0 {
		t.Fatalf("event 3 = %+v", evs[3])
	}
	if evs[4].Process != "<unknown>" || evs[4].PID != 0 {
		t.Fatalf("event 4 = %+v", evs[4])
	}
}

func TestNormalizePCI(t *testing.T) {
	for in, want := range map[string]string{
		"00000000:51:00.0": "0000:51:00",
		"PCI:0000:4E:00":   "0000:4e:00",
		"0000:4e:00.1":     "0000:4e:00",
		"3:00":             "0000:03:00",
		"0001:c4:00.0":     "0001:c4:00",
	} {
		if got := NormalizePCI(in); got != want {
			t.Errorf("NormalizePCI(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestScanSickNode(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", "../../testdata/synthetic/sick-node")
	ctx := context.Background()
	text, src, err := ReadKernelLog(ctx)
	if err != nil || src != "dmesg -T" {
		t.Fatalf("ReadKernelLog: %q %v", src, err)
	}
	gpus, err := GPUMap(ctx)
	if err != nil || len(gpus) != 4 || gpus[2].PCI != "0000:47:00" {
		t.Fatalf("GPUMap = %+v, %v", gpus, err)
	}
	sum := Summarize(Parse(text, src), gpus)
	if len(sum) != 4 {
		t.Fatalf("summaries = %+v", sum)
	}
	if *sum[0].GPU != 2 || sum[0].Worst != DrainNode || sum[0].Codes[0].Code != 79 {
		t.Fatalf("worst first: %+v", sum[0])
	}
	var g3 GPUSummary
	for _, s := range sum {
		if s.GPU != nil && *s.GPU == 3 {
			g3 = s
		}
	}
	if g3.Total != 2 || CodeList(g3.Codes) != "74×2" || g3.Worst != ResetGPU {
		t.Fatalf("gpu3 = %+v", g3)
	}
}

func TestKernelLogUnreadable(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", "../../testdata/vast-a100x2")
	_, _, err := ReadKernelLog(context.Background())
	if err == nil || !strings.Contains(err.Error(), "kernel log not readable") {
		t.Fatalf("err = %v", err)
	}
}

func TestCommandRenders(t *testing.T) {
	var buf bytes.Buffer
	old := ui.Out
	ui.Out = &buf
	defer func() { ui.Out = old }()
	t.Setenv("GPUDX_FIXTURES", "../../testdata/synthetic/sick-node")
	cmd := NewCommand()
	cmd.SetArgs([]string{"79", "48"})
	if err := cmd.Execute(); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(buf.String(), "GPU has fallen off the bus") || !strings.Contains(buf.String(), "Double Bit ECC Error") {
		t.Fatalf("explain output:\n%s", buf.String())
	}
	buf.Reset()
	cmd = NewCommand()
	cmd.SetArgs([]string{"--scan", "../../testdata/synthetic/kernel-xid.log"})
	err := cmd.Execute()
	if err == nil {
		t.Fatal("want exit 2 for a log with Xid 79")
	}
	if !strings.Contains(buf.String(), "DRAIN NODE") {
		t.Fatalf("scan output:\n%s", buf.String())
	}
}
