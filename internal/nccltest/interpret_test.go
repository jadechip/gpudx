package nccltest

import (
	"bytes"
	"context"
	"strings"
	"testing"

	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

const (
	a100x4comm = "../../testdata/vast-a100x4/comm"
	a100x4idle = "../../testdata/vast-a100x4/idle"
)

// NCCL's own log lines from a live run (NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH,P2P).
func TestLogFacts(t *testing.T) {
	def := Parse(read(t, a100x4comm+"/all_reduce_perf__-b_8M_-e_512M_-f_4_-g_4_-n_10_-w_2.txt"))
	l := def.Log
	if l.AllDirectP2P == nil || *l.AllDirectP2P || l.AllCudaP2P == nil || !*l.AllCudaP2P || !strings.HasPrefix(l.P2PCheck, "isAllDirectP2p 0") {
		t.Errorf("p2p check = %+v", l)
	}
	if l.GraphType != "PHB/PIX" || l.Nodes != 1 || l.Network != "Socket" || !def.SingleNode() || len(def.Hosts) != 1 {
		t.Errorf("log facts = %+v hosts %v", l, def.Hosts)
	}
	if def.MainTransport().Name != "SHM/direct" || def.NCCLVersion != "2.30.7+cuda13.3" || len(def.Rows) != 4 {
		t.Errorf("run = %s %s %d rows", def.MainTransport().Name, def.NCCLVersion, len(def.Rows))
	}
	sys := Parse(read(t, a100x4comm+"/env__NCCL_P2P_LEVEL=SYS_all_reduce_perf_-b_512M_-e_512M_-f_4_-g_4_-n_10_-w_2.txt"))
	if sys.MainTransport().Name != "P2P/direct pointer" || sys.Log.Env("NCCL_P2P_LEVEL") != "SYS" || !*sys.Log.AllDirectP2P {
		t.Errorf("P2P_LEVEL=SYS run = %s %+v", sys.MainTransport().Name, sys.Log)
	}
	ev := LogEvidence(sys)
	var b strings.Builder
	for _, e := range ev {
		b.WriteString(e.Measured + " · " + e.Note + "\n")
	}
	if !strings.Contains(b.String(), "NCCL_P2P_LEVEL set by environment to SYS") || !strings.Contains(b.String(), "NCCL uses direct P2P between every pair") {
		t.Errorf("evidence:\n%s", b.String())
	}
}

func TestCommandFlags(t *testing.T) {
	n, a := Command(Options{Op: "all_reduce", Min: "8M", Max: "512M", Factor: 4, GPUs: 4, Iters: 10, Warmup: 2})
	if n != "all_reduce_perf" || strings.Join(a, " ") != "-b 8M -e 512M -f 4 -g 4 -n 10 -w 2" {
		t.Errorf("command = %s %v", n, a)
	}
	// unset factor/iters/warmup keep the historical command line (fixture names)
	_, a = Command(Options{Op: "all_reduce", Min: "8M", Max: "1G", GPUs: 4})
	if strings.Join(a, " ") != "-b 8M -e 1G -f 2 -g 4" {
		t.Errorf("default command = %v", a)
	}
	if !ValidOp("reduce") || !ValidOp("broadcast") {
		t.Error("reduce and broadcast are ops")
	}
	t.Setenv("GPUDX_FIXTURES", a100x4idle)
	o := Options{Op: "all_reduce", Min: "8M", Max: "1G", Factor: 1}
	if err := Validate(context.Background(), &o); err == nil {
		t.Error("factor 1 should be rejected")
	}
	o = Options{Op: "all_reduce_perf", Min: "8M", Max: "1G"}
	if err := Validate(context.Background(), &o); err != nil || o.GPUs != 4 || o.Op != "all_reduce" {
		t.Errorf("validate = %v %+v", err, o)
	}
}

func TestExpectFor(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", a100x4idle)
	e := ExpectSMI(context.Background(), 4)
	if e.Fabric != "PCIe" || e.LimitGB < 31.4 || e.LimitGB > 31.6 || e.Desc != "PCIe Gen4 x16, per direction" {
		t.Errorf("A100 PCIe = %+v", e)
	}
	t.Setenv("GPUDX_FIXTURES", vast)
	e = ExpectSMI(context.Background(), 2)
	if e.Fabric != "NVLink" || e.LimitGB != 300 || e.Desc != "NVLink 12 links × 25 GB/s, per direction" {
		t.Errorf("A100 SXM NV12 = %+v", e)
	}
	// a GPU trained at x8 caps the reference
	gpus := []smi.GPU{{Index: 0, PCIe: smi.PCIe{Gen: 4, MaxGen: 4, Width: 16, MaxWidth: 16}}, {Index: 1, PCIe: smi.PCIe{Gen: 1, MaxGen: 4, Width: 8, MaxWidth: 16}}}
	if e := ExpectFor(nil, gpus, nil, 2); !strings.Contains(e.Desc, "Gen4 x8") {
		t.Errorf("x8 = %+v", e)
	}
}

func TestInterpret(t *testing.T) {
	e := Expectation{Fabric: "PCIe", LimitGB: 31.5, Desc: "PCIe Gen4 x16, per direction"}
	r := Parse(read(t, a100x4idle+"/all_reduce_perf__-b_8M_-e_1G_-f_2_-g_4.txt"))
	f := Interpret(r, e)
	if !f.Preliminary || f.Severity != report.Warn || !strings.HasPrefix(f.Title, "Observed 4.2 GB/s bus bandwidth") || !strings.Contains(f.Title, "13% of reference — warrants investigation") {
		t.Errorf("interpret = %+v", f)
	}
	ok := &Result{Op: "all_reduce", GPUs: 4, Rows: []Row{{Size: 1 << 30, OOP: Perf{BusBW: 19.8}}}, PeakBusBW: 19.8, PeakSize: 1 << 30}
	if f := Interpret(ok, e); f.Severity != report.OK || !strings.Contains(f.Title, "in line with this link") {
		t.Errorf("19.8 on Gen4 x16 = %+v", f)
	}
	if f, expr := BusBWFactor("all_gather", 4); f != 0.75 || expr != "(n−1)/n" {
		t.Errorf("busbw factor = %v %s", f, expr)
	}
	// nccl bench: the ratio alone is preliminary, not a hard failure
	if v := Judge(r, e, false); v.Hard() || v.Kind != "ratio" {
		t.Errorf("judge = %+v", v)
	}
}

// nccl compare adds NCCL_P2P_LEVEL=SYS when NCCL did not use P2P although CUDA allows it.
func TestCompareAddsP2PLevel(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", a100x4idle)
	rep := Compare(context.Background(), Options{Op: "all_reduce", Min: "8M", Max: "512M", GPUs: 4}, nil)
	if len(rep.Rows) != 4 || rep.Rows[1].Variant.Label != "NCCL_P2P_LEVEL=SYS" || rep.P2POK == nil || !*rep.P2POK {
		t.Fatalf("rows = %+v", rep.Rows)
	}
	s := rep.Rows[1]
	if s.Transport.Class != "P2P" || s.PeakBusBW < 19 || s.Wrong != 0 || s.Slowdown > 0.3 {
		t.Errorf("P2P_LEVEL=SYS row = %+v", s)
	}
	var buf bytes.Buffer
	old := ui.Out
	ui.Out = &buf
	defer func() { ui.Out = old }()
	RenderCompare(rep)
	if !strings.Contains(buf.String(), "NCCL skipped P2P although CUDA allows it") || !strings.Contains(buf.String(), "4.7× faster") {
		t.Fatalf("render:\n%s", buf.String())
	}
}

// nccl bench replays the fixture recorded with the old arguments.
func TestBenchReplayOldArgs(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", a100x4idle)
	r, err := Run(context.Background(), Options{Op: "all_reduce", Min: "8M", Max: "1G", GPUs: 4})
	if err != nil || r.PeakBusBW < 4 {
		t.Fatalf("run = %+v, %v", r, err)
	}
	var buf bytes.Buffer
	old := ui.Out
	ui.Out = &buf
	defer func() { ui.Out = old }()
	e := ExpectSMI(context.Background(), 4)
	RenderBench(r, e, Judge(r, e, false))
	out := buf.String()
	if !strings.Contains(out, "(preliminary)") || !strings.Contains(out, "NCCL used SHM/direct") || strings.Contains(out, "just 13%") {
		t.Fatalf("render:\n%s", out)
	}
}
