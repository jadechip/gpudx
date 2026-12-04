package nccltest

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/jadechip/gpudx/internal/health"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/ui"
)

const vast = "../../testdata/vast-a100x2"

func read(t *testing.T, p string) string {
	t.Helper()
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func vastExpectation(t *testing.T) Expectation {
	links := health.ParseNVLinkStatus(read(t, vast+"/nvidia-smi__nvlink_-s.txt"))
	conn := ParseTopo(read(t, vast+"/nvidia-smi__topo_-m.txt"))
	return ExpectFrom(links, conn, nil, 2)
}

func TestParsePartialRealRun(t *testing.T) {
	r := Parse(read(t, vast+"/nccl-tests/all_reduce_perf_nvlink_partial.txt"))
	if len(r.Rows) != 3 {
		t.Fatalf("rows = %+v", r.Rows)
	}
	if r.PeakBusBW != 175.50 || r.PeakSize != 134217728 || r.AvgBusBW != 126.832 || r.Wrong != 0 {
		t.Fatalf("peak %v at %d, avg %v, wrong %d", r.PeakBusBW, r.PeakSize, r.AvgBusBW, r.Wrong)
	}
	row := r.Rows[0]
	if row.Size != 8388608 || row.Type != "float" || row.Redop != "sum" || row.Root != -1 || row.OOP.TimeUS != 109.02 || row.IP.BusBW != 82.06 {
		t.Fatalf("row0 = %+v", row)
	}
	if r.Op != "all_reduce" {
		t.Fatalf("op = %q", r.Op)
	}
}

func TestTopologyVast(t *testing.T) {
	conn := ParseTopo(read(t, vast+"/nvidia-smi__topo_-m.txt"))
	if conn[0][1] != "NV12" || conn[1][0] != "NV12" || !AllNVLink(conn, 2) {
		t.Fatalf("conn = %v", conn)
	}
	e := vastExpectation(t)
	if e.Fabric != "NVLink" || e.LimitGB != 300 || !strings.Contains(e.Desc, "12 NVLinks × 25 GB/s") {
		t.Fatalf("expectation = %+v", e)
	}
}

func TestExpectPCIe(t *testing.T) {
	rows := []health.Row{
		{"index": "0", "pcie.link.gen.max": "4", "pcie.link.width.max": "16", "pcie.link.width.current": "16"},
		{"index": "1", "pcie.link.gen.max": "4", "pcie.link.width.max": "16", "pcie.link.width.current": "8"},
	}
	conn := map[int]map[int]string{0: {0: "X", 1: "SYS"}, 1: {0: "SYS", 1: "X"}}
	e := ExpectFrom(nil, conn, rows, 2)
	if e.Fabric != "PCIe" || e.LimitGB < 15 || e.LimitGB > 16 || !strings.Contains(e.Desc, "Gen4 x8") {
		t.Fatalf("expectation = %+v (a GPU stuck at x8 limits the ring)", e)
	}
}

func TestTransports(t *testing.T) {
	for file, want := range map[string]string{
		"transport-p2p.log":    "P2P/CUMEM/read",
		"transport-shm.log":    "SHM/direct/direct",
		"transport-socket.log": "NET/Socket/0",
	} {
		r := Parse(read(t, vast+"/logs/"+file))
		if got := r.MainTransport().Name; got != want {
			t.Errorf("%s: transport %q, want %q", file, got, want)
		}
		if r.NCCLVersion != "2.29.7+cuda12.9" {
			t.Errorf("%s: NCCL version %q", file, r.NCCLVersion)
		}
	}
	if Classify("NET/IB/0/GDRDMA") != "NET/IB" || !strings.Contains(Describe(Transport{Name: "NET/IB/0/GDRDMA", Class: "NET/IB"}, false), "GPUDirect") {
		t.Fatal("IB classification")
	}
}

func TestJudge(t *testing.T) {
	e := vastExpectation(t)
	partial := Parse(read(t, vast+"/nccl-tests/all_reduce_perf_nvlink_partial.txt") + read(t, vast+"/logs/transport-p2p.log"))
	v := Judge(partial, e, false)
	if v.Level != ui.Good || !strings.Contains(v.Explain, "--max 1G") {
		t.Fatalf("NV12 at 128 MiB: %+v", v)
	}
	// same numbers but NCCL went through shared memory: NVLink not used
	shm := Parse(read(t, vast+"/nccl-tests/all_reduce_perf_nvlink_partial.txt") + read(t, vast+"/logs/transport-shm.log"))
	if v := Judge(shm, e, false); v.Level != ui.Bad || !strings.Contains(v.Summary, "NOT using NVLink") {
		t.Fatalf("shm fallback: %+v", v)
	}
	if v := Judge(shm, e, true); v.Level != ui.Info {
		t.Fatalf("deliberate env: %+v", v)
	}
	slow := &Result{Rows: []Row{{Size: 1 << 30, OOP: Perf{BusBW: 40}}}, PeakBusBW: 40, PeakSize: 1 << 30}
	if v := Judge(slow, e, false); v.Level != ui.Bad {
		t.Fatalf("40 GB/s on NV12: %+v", v)
	}
	wrong := &Result{Rows: []Row{{Size: 1 << 30, OOP: Perf{BusBW: 230, Wrong: 3}}}, PeakBusBW: 230, Wrong: 3}
	if v := Judge(wrong, e, false); v.Level != ui.Bad || !strings.Contains(v.Summary, "wrong") {
		t.Fatalf("wrong results: %+v", v)
	}
}

func TestParseFailure(t *testing.T) {
	r := Parse(read(t, "../../testdata/synthetic/nccl/all_reduce_perf_unhandled_cuda.txt"))
	if len(r.Rows) != 0 || len(r.Errors) < 2 || r.NCCLVersion != "2.32.1+cuda13.0" || r.TestVersion != "2.19.7" {
		t.Fatalf("result = %+v", r)
	}
	v := Judge(r, Expectation{}, false)
	if v.Level != ui.Bad || !strings.Contains(v.Explain, "newer CUDA than the driver") {
		t.Fatalf("verdict = %+v", v)
	}
}

func TestRunReplayAndRender(t *testing.T) {
	dir := t.TempDir()
	out := read(t, vast+"/nccl-tests/all_reduce_perf_nvlink_partial.txt") + read(t, vast+"/logs/transport-p2p.log")
	name, args := "all_reduce_perf", []string{"-b", "8M", "-e", "128M", "-f", "2", "-g", "2"}
	if err := os.WriteFile(filepath.Join(dir, runx.FixtureName(name, args)), []byte(out), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GPUDX_FIXTURES", dir)
	r, err := Run(context.Background(), Options{Op: "all_reduce", Min: "8M", Max: "128M", GPUs: 2})
	if err != nil {
		t.Fatal(err)
	}
	if r.Command != "all_reduce_perf -b 8M -e 128M -f 2 -g 2" || r.PeakBusBW != 175.5 {
		t.Fatalf("run = %+v", r)
	}
	n, a := Command(Options{Op: "all_reduce", Min: "8M", Max: "1G", GPUs: 2, Env: []string{"NCCL_P2P_DISABLE=1"}})
	if n != "env" || strings.Join(a, " ") != "NCCL_P2P_DISABLE=1 all_reduce_perf -b 8M -e 1G -f 2 -g 2" {
		t.Fatalf("env command = %s %v", n, a)
	}
	var buf bytes.Buffer
	old := ui.Out
	ui.Out = &buf
	defer func() { ui.Out = old }()
	RenderBench(r, vastExpectation(t), Judge(r, vastExpectation(t), false))
	if !strings.Contains(buf.String(), "128 MiB") || !strings.Contains(buf.String(), "P2P/CUMEM/read") {
		t.Fatalf("render:\n%s", buf.String())
	}
}

func TestHelpers(t *testing.T) {
	if VersionFromCode("22907") != "2.29.7" || VersionFromCode("2708") != "2.7.8" {
		t.Fatal("VersionFromCode")
	}
	for in, want := range map[string]int64{"8M": 8 << 20, "1G": 1 << 30, "512K": 512 << 10, "4096": 4096} {
		if got, err := ParseSize(in); err != nil || got != want {
			t.Errorf("ParseSize(%q) = %d, %v", in, got, err)
		}
	}
	if _, err := ParseSize("big"); err == nil {
		t.Error("ParseSize should reject garbage")
	}
	if HumanSize(1<<30) != "1 GiB" || HumanSize(8<<20) != "8 MiB" {
		t.Error("HumanSize")
	}
	if !ValidOp("alltoall") || !ValidOp("all_gather_perf") || ValidOp("allreduce") {
		t.Error("ValidOp")
	}
}

func table(busbw ...float64) string {
	var b strings.Builder
	b.WriteString("#  size  count  type redop root  time algbw busbw #wrong  time algbw busbw #wrong\n")
	size := int64(8 << 20)
	for _, bw := range busbw {
		b.WriteString(strings.Join([]string{
			itoa(size), itoa(size / 4), "float", "sum", "-1",
			"100.0", ftoa(bw), ftoa(bw), "0", "100.0", ftoa(bw), ftoa(bw), "0"}, " ") + "\n")
		size *= 4
	}
	return b.String()
}

func itoa(n int64) string   { return strconv.FormatInt(n, 10) }
func ftoa(f float64) string { return strconv.FormatFloat(f, 'f', 2, 64) }

func TestCompareReplay(t *testing.T) {
	dir := t.TempDir()
	args := []string{"-b", "8M", "-e", "512M", "-f", "2", "-g", "2"}
	write := func(name string, a []string, out string) {
		if err := os.WriteFile(filepath.Join(dir, runx.FixtureName(name, a)), []byte(out), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("all_reduce_perf", args, table(80, 160, 200, 210)+read(t, vast+"/logs/transport-p2p.log"))
	write("env", append([]string{"NCCL_P2P_DISABLE=1", "all_reduce_perf"}, args...), table(12, 18, 20, 21)+read(t, vast+"/logs/transport-shm.log"))
	write("env", append([]string{"NCCL_P2P_DISABLE=1", "NCCL_SHM_DISABLE=1", "all_reduce_perf"}, args...), table(1.5, 2, 2.1, 2.1)+read(t, vast+"/logs/transport-socket.log"))
	t.Setenv("GPUDX_FIXTURES", dir)
	rep := Compare(context.Background(), Options{Op: "all_reduce", Min: "8M", Max: "512M", GPUs: 2}, nil)
	if len(rep.Rows) != 3 {
		t.Fatalf("rows = %+v", rep.Rows)
	}
	want := []struct {
		class string
		peak  float64
		slow  float64
	}{{"P2P", 210, 1}, {"SHM", 21, 10}, {"NET/Socket", 2.1, 100}}
	for i, w := range want {
		r := rep.Rows[i]
		if r.Error != "" || r.Transport.Class != w.class || r.PeakBusBW != w.peak || r.Slowdown < w.slow-0.01 || r.Slowdown > w.slow+0.01 {
			t.Errorf("row %d = %+v, want %+v", i, r, w)
		}
	}
	var buf bytes.Buffer
	old := ui.Out
	ui.Out = &buf
	defer func() { ui.Out = old }()
	RenderCompare(rep)
	if !strings.Contains(buf.String(), "100×") || !strings.Contains(buf.String(), "TCP sockets") {
		t.Fatalf("render:\n%s", buf.String())
	}
}
