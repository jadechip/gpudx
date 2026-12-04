package comm

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jadechip/gpudx/internal/nccltest"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/smi"
)

const (
	a100x4   = "../../testdata/vast-a100x4/comm"
	a100x4p2 = "../../testdata/vast-a100x4/comm/p2p-disabled"
	a100x4so = "../../testdata/vast-a100x4/comm/socket"
	a100x4id = "../../testdata/vast-a100x4/idle"
	a100x2   = "../../testdata/vast-a100x2"
)

func qa(t *testing.T, d *report.Doc, q string) report.QA {
	t.Helper()
	for _, x := range d.QA {
		if x.Q == q {
			return x
		}
	}
	t.Fatalf("no QA %q in %+v", q, d.QA)
	return report.QA{}
}

func section(t *testing.T, d *report.Doc, id string) *report.Section {
	t.Helper()
	for _, s := range d.Sections {
		if s.ID == id {
			return s
		}
	}
	t.Fatalf("no section %q", id)
	return nil
}

// The whole diagnosis recorded live on 4× A100 PCIe (GPUs meet at NODE, no NVLink):
// NCCL picks shared memory at 4.2 GB/s; NCCL_P2P_LEVEL=SYS gives P2P at 19.8 GB/s.
func TestInvestigateA100PCIe(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", a100x4)
	d := Investigate(context.Background(), Options{})

	if b := qa(t, d, "Bottleneck?"); !strings.Contains(b.A, "NCCL configuration, not hardware") || !strings.Contains(b.A, "19.8 GB/s with P2P") || b.Severity != report.Bad {
		t.Errorf("Bottleneck? = %+v", b)
	}
	if tr := qa(t, d, "Transport?"); !strings.HasPrefix(tr.A, "SHM/direct") || tr.Severity != report.Warn {
		t.Errorf("Transport? = %+v", tr)
	}
	if l := qa(t, d, "Links?"); l.A != "PCIe Gen4 x16 on all 4 GPUs; no NVLink" || l.Severity != report.OK {
		t.Errorf("Links? = %+v", l)
	}
	if p := qa(t, d, "P2P?"); !strings.Contains(p.A, "OK for all 6 pairs") || !strings.Contains(p.A, "didn't use it") {
		t.Errorf("P2P? = %+v", p)
	}
	if f := qa(t, d, "Fix?"); !strings.HasPrefix(f.A, "export NCCL_P2P_LEVEL=SYS → 4.7× faster") {
		t.Errorf("Fix? = %+v", f)
	}

	// Topology in plain words.
	topo := section(t, d, "topology")
	if !strings.Contains(topo.Findings[0].Title, "All 6 GPU pairs meet only at the CPU's PCIe host bridges (NODE)") {
		t.Errorf("topology finding = %q", topo.Findings[0].Title)
	}
	// The benchmark: transport is evidence from the same run, interpretation is preliminary.
	bench := section(t, d, "bench")
	var interp, transport *report.Finding
	for i := range bench.Findings {
		f := &bench.Findings[i]
		if strings.HasPrefix(f.Title, "Observed") {
			interp = f
		}
		if strings.HasPrefix(f.Title, "NCCL used") {
			transport = f
		}
	}
	if interp == nil || !interp.Preliminary || interp.Severity != report.Warn ||
		!strings.Contains(interp.Title, "Observed 4.2 GB/s bus bandwidth") || !strings.Contains(interp.Title, "reference ≈31.5 GB/s (PCIe Gen4 x16, per direction); 13% of reference — warrants investigation") ||
		!strings.Contains(interp.Detail, "75–85%") || !strings.Contains(interp.Detail, "algbw") {
		t.Errorf("interpretation = %+v", interp)
	}
	if transport == nil || !strings.Contains(transport.Title, "SHM/direct on all 16 channel connections") {
		t.Fatalf("transport = %+v", transport)
	}
	ev := evidenceText(transport.Evidence)
	if !strings.Contains(ev, "isAllDirectP2p 0") || !strings.Contains(ev, "isAllCudaP2p 1") || !strings.Contains(ev, "type PHB/PIX") {
		t.Errorf("transport evidence:\n%s", ev)
	}

	// The experiment that pins it down, with a Changes next step.
	exp := section(t, d, "experiments")
	if len(exp.Findings) != 1 {
		t.Fatalf("experiment findings = %+v", exp.Findings)
	}
	f := exp.Findings[0]
	want := "NCCL skipped P2P because the GPUs only meet at the CPU's PCIe host bridges (NODE), above NCCL's default P2P level; CUDA says P2P works here; NCCL_P2P_LEVEL=SYS made all_reduce 4.7× faster (4.2→19.8 GB/s) with correct results"
	if f.Title != want || f.Severity != report.Bad {
		t.Errorf("experiment finding:\n got %q (%s)\nwant %q", f.Title, f.Severity, want)
	}
	if len(f.Next) != 1 || f.Next[0].Cmd != "export NCCL_P2P_LEVEL=SYS" || !f.Next[0].Changes || !strings.Contains(f.Next[0].Text, "validate on your platform") {
		t.Errorf("next step = %+v", f.Next)
	}
	if !strings.Contains(evidenceText(f.Evidence), "NCCL_P2P_LEVEL set by environment to SYS") {
		t.Errorf("experiment evidence:\n%s", evidenceText(f.Evidence))
	}
	if d.ExitCode() != 2 {
		t.Errorf("exit code = %d", d.ExitCode())
	}

	// Every output format renders.
	for _, format := range []string{"text", "md", "html", "json"} {
		var b bytes.Buffer
		if err := d.Render(format, &b); err != nil || b.Len() == 0 {
			t.Errorf("render %s: %v (%d bytes)", format, err, b.Len())
		}
	}
	if txt := d.String(); !strings.Contains(txt, "Bottleneck?") || !strings.Contains(txt, "P2P/direct pointer") {
		t.Errorf("text output:\n%s", txt)
	}
}

func evidenceText(es []report.Evidence) string {
	var b strings.Builder
	for _, e := range es {
		b.WriteString(e.Source + " | " + e.Measured + " | " + e.Note + "\n")
	}
	return b.String()
}

// The user's own sweep (-b 8M -e 1G -f 2 -g 4) replays too; the experiment reruns 512 MiB.
func TestInvestigateUserSweep(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", a100x4)
	o := Options{Bench: BenchOptions{Options: nccltest.Options{Min: "8M", Max: "1G", Factor: 2, GPUs: 4}}}
	d := Investigate(context.Background(), o)
	run := section(t, d, "bench").Data.(*BenchRun)
	if run.Command != "all_reduce_perf -b 8M -e 1G -f 2 -g 4 -n 10 -w 2" || len(run.Result.Rows) != 8 {
		t.Fatalf("run = %s, %d rows", run.Command, len(run.Result.Rows))
	}
	diag := section(t, d, "experiments").Data.(*Diagnosis)
	if len(diag.Experiments) != 1 || diag.Experiments[0].Size != 512<<20 || diag.Experiments[0].Via.Name != "P2P/direct pointer" {
		t.Fatalf("experiments = %+v", diag.Experiments)
	}
}

// NCCL_P2P_DISABLE=1 in the environment: undoing it alone does not help (NODE is beyond
// NCCL's default P2P level), undoing it and widening the level does.
func TestInvestigateP2PDisabled(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", a100x4p2)
	d := Investigate(context.Background(), Options{})
	diag := section(t, d, "experiments").Data.(*Diagnosis)
	if len(diag.Experiments) != 2 || diag.Experiments[0].Name != "NCCL_P2P_DISABLE=0" || diag.Experiments[1].Name != "NCCL_P2P_DISABLE=0 NCCL_P2P_LEVEL=SYS" {
		t.Fatalf("experiments = %+v", diag.Experiments)
	}
	if diag.Fix == nil || diag.Fix.Cmd != "unset NCCL_P2P_DISABLE; export NCCL_P2P_LEVEL=SYS" || !diag.Fix.Changes {
		t.Errorf("fix = %+v", diag.Fix)
	}
	if !strings.Contains(diag.Cause, "NCCL_P2P_DISABLE=1 and NCCL's default P2P level") {
		t.Errorf("cause = %q", diag.Cause)
	}
	if !strings.Contains(diag.Findings[1].Title, "undoing it alone changes nothing") {
		t.Errorf("finding = %q", diag.Findings[1].Title)
	}
	nccl := section(t, d, "nccl")
	if !strings.Contains(nccl.Findings[0].Title, "NCCL_P2P_DISABLE=1 (environment)") || nccl.Findings[0].Severity != report.Warn {
		t.Errorf("nccl settings finding = %+v", nccl.Findings[0])
	}
}

// NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1: TCP sockets between GPUs of one node (NCCL even
// counts 4 nodes). Undoing both brings shared memory back; P2P also needs the wider level.
func TestInvestigateSockets(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", a100x4so)
	d := Investigate(context.Background(), Options{})
	if tr := qa(t, d, "Transport?"); !strings.HasPrefix(tr.A, "NET/Socket/0") || tr.Severity != report.Warn {
		t.Errorf("Transport? = %+v", tr)
	}
	diag := section(t, d, "experiments").Data.(*Diagnosis)
	if len(diag.Experiments) != 2 || diag.Experiments[0].Name != "NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0" || diag.Experiments[0].Via.Class != "SHM" {
		t.Fatalf("experiments = %+v", diag.Experiments)
	}
	if diag.Fix == nil || diag.Fix.Cmd != "unset NCCL_P2P_DISABLE NCCL_SHM_DISABLE; export NCCL_P2P_LEVEL=SYS" {
		t.Errorf("fix = %+v", diag.Fix)
	}
	last := diag.Findings[len(diag.Findings)-1].Title
	if !strings.Contains(last, "forced NCCL onto TCP sockets (undoing them alone: SHM/direct, 3.0× faster)") || !strings.Contains(last, "14× faster (1.4→19.7 GB/s)") {
		t.Errorf("finding = %q", last)
	}
	bench := section(t, d, "bench")
	if tf := bench.Findings[1]; !strings.Contains(tf.Detail, "NCCL counted 4 nodes of one rank each") {
		t.Errorf("transport detail = %q", tf.Detail)
	}
}

// --no-try: no experiments, but the plan and a likely cause.
func TestNoTry(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", a100x4)
	d := Investigate(context.Background(), Options{NoTry: true})
	exp := section(t, d, "experiments")
	if !strings.Contains(exp.Skipped, "--no-try") || !strings.Contains(exp.Skipped, "NCCL_P2P_LEVEL=SYS") {
		t.Errorf("skipped = %q", exp.Skipped)
	}
	if b := qa(t, d, "Bottleneck?"); !strings.Contains(b.A, "likely NCCL configuration") {
		t.Errorf("Bottleneck? = %+v", b)
	}
}

// Static checks on the NVLink box: sensible without a benchmark.
func TestNoBenchNVLink(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", a100x2)
	d := Investigate(context.Background(), Options{NoBench: true})
	if b := qa(t, d, "Bottleneck?"); !strings.Contains(b.A, "not measured (--no-bench)") || !strings.Contains(b.A, "≈300 GB/s (NVLink 12 links × 25 GB/s") {
		t.Errorf("Bottleneck? = %+v", b)
	}
	if l := qa(t, d, "Links?"); !strings.Contains(l.A, "NVLink 12×25 GB/s up, no errors") || !strings.Contains(l.A, "both GPUs") {
		t.Errorf("Links? = %+v", l)
	}
	topo := section(t, d, "topology")
	if topo.Findings[0].Title != "GPU0↔GPU1 joined by NVLink (NV12)" || topo.Findings[0].Severity != report.OK {
		t.Errorf("topology = %+v", topo.Findings[0])
	}
	if s := section(t, d, "bench"); s.Skipped == "" {
		t.Error("bench should be skipped")
	}
	if d.ExitCode() != 0 {
		t.Errorf("exit code %d for a healthy static check", d.ExitCode())
	}
}

// Other processes on the GPUs: the benchmark is skipped unless forced.
func TestBenchSkipsBusyGPUs(t *testing.T) {
	dir := t.TempDir()
	ents, _ := os.ReadDir(a100x2)
	for _, e := range ents {
		if !e.IsDir() {
			b, _ := os.ReadFile(filepath.Join(a100x2, e.Name()))
			_ = os.WriteFile(filepath.Join(dir, e.Name()), b, 0o644)
		}
	}
	_ = os.WriteFile(filepath.Join(dir, "all_reduce_perf__-b_8M_-e_512M_-f_4_-g_2_-n_10_-w_2.txt"), nil, 0o644)
	t.Setenv("GPUDX_FIXTURES", dir)
	s := ProbeBench(context.Background(), BenchOptions{})
	if !strings.Contains(s.Skipped, "processes are using GPU 0-1") || !strings.Contains(s.Skipped, "--force") {
		t.Fatalf("skipped = %q", s.Skipped)
	}
}

// Exported probes work standalone (for gpudx report).
func TestProbes(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", a100x4)
	ctx := context.Background()
	if s := ProbeTopology(ctx); s.Skipped != "" || len(s.Tables) == 0 {
		t.Errorf("topology: %+v", s)
	}
	if s := ProbeLinks(ctx); s.Skipped != "" || s.Findings[0].Severity != report.OK {
		t.Errorf("links: %+v", s.Findings)
	}
	if s := ProbeP2P(ctx); s.Skipped != "" || !s.Data.(*P2PData).AllOK {
		t.Errorf("p2p: %+v", s)
	}
	if s := ProbeNCCL(ctx); len(s.Findings) == 0 {
		t.Errorf("nccl: %+v", s)
	}
	if s := ProbeBench(ctx, BenchOptions{}); s.Skipped != "" || !s.Data.(*BenchRun).Ran() {
		t.Errorf("bench: %+v", s)
	}
}

// A GPU below its max PCIe generation while idle is re-checked under load.
func TestPCIeIdleAndLoad(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", a100x4id)
	f := newFacts(context.Background())
	f.nodeOnce.Do(func() {})
	f.node = &smi.Node{GPUs: []smi.GPU{
		{Index: 0, Name: "NVIDIA A100-PCIE-40GB", PCIe: smi.PCIe{Gen: 1, MaxGen: 4, Width: 16, MaxWidth: 16, Replays: 0}, Util: smi.Util{GPU: 0}},
		{Index: 1, Name: "NVIDIA A100-PCIE-40GB", PCIe: smi.PCIe{Gen: 4, MaxGen: 4, Width: 8, MaxWidth: 16, Replays: 150}, Util: smi.Util{GPU: 0}},
	}}
	s := linksSection(f, nil)
	titles := findingTitles(s)
	if !strings.Contains(titles, "GPU 0 at PCIe Gen1 of Gen4 while idle: normal power saving, re-check under load") ||
		!strings.Contains(titles, "GPU 1: PCIe link trained at x8 of x16") || !strings.Contains(titles, "up to 150 since the last reset") {
		t.Errorf("idle findings:\n%s", titles)
	}
	if !needLoadCheck(f.node.GPUs, 2) {
		t.Error("needLoadCheck")
	}
	load, busy := parseLoad("0, 4, 16, 97\n1, 4, 8, 96\n", 2)
	if !busy || len(load) != 2 || load[0].Gen != 4 {
		t.Fatalf("parseLoad = %+v %v", load, busy)
	}
	s = linksSection(f, load[:1])
	if titles := findingTitles(s); strings.Contains(titles, "while idle") {
		t.Errorf("after the load check the idle note should go:\n%s", titles)
	}
	stuck, _ := parseLoad("0, 3, 16, 99\n", 1)
	if titles := findingTitles(linksSection(f, stuck)); !strings.Contains(titles, "stays at PCIe Gen3 of Gen4 under load") {
		t.Errorf("stuck gen:\n%s", titles)
	}
}

func findingTitles(s *report.Section) string {
	var b strings.Builder
	for _, f := range s.Findings {
		b.WriteString(string(f.Severity) + " " + f.Title + "\n")
	}
	return b.String()
}

func TestHelpers(t *testing.T) {
	if sizeArg(512<<20) != "512M" || sizeArg(1<<30) != "1G" || sizeArg(3000) != "3000" {
		t.Error("sizeArg")
	}
	r := &nccltest.Result{Rows: []nccltest.Row{{Size: 8 << 20}, {Size: 512 << 20}, {Size: 1 << 30}}}
	if expSize(r) != 512<<20 {
		t.Errorf("expSize = %d", expSize(r))
	}
}
