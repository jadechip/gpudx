package gpucmd

import (
	"bytes"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/cli"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

const (
	vast = "vast-a100x2"
	dgx  = "synthetic/dgx-a100x8-hang"
	hgx  = "synthetic/hgx-h100x8-degraded"
	v100 = "synthetic/pcie-v100x4-old"
)

// run executes `gpudx <args>` against a fixture directory and returns what it printed.
func run(t *testing.T, fixtures string, args ...string) (string, error) {
	t.Helper()
	if strings.HasPrefix(fixtures, "/") {
		t.Setenv("GPUDX_FIXTURES", fixtures)
	} else {
		t.Setenv("GPUDX_FIXTURES", "../../testdata/"+fixtures)
	}
	var buf bytes.Buffer
	old := ui.Out
	ui.Out = &buf
	defer func() { ui.Out = old }()
	root := cli.NewRoot(NewCommands()...)
	root.SetArgs(append(args, "--no-color"))
	root.SetOut(&buf)
	root.SetErr(&buf)
	err := root.Execute()
	app.Opts.JSON = false
	return buf.String(), err
}

func mustRun(t *testing.T, fixtures string, args ...string) string {
	t.Helper()
	out, err := run(t, fixtures, args...)
	if err != nil {
		t.Fatalf("gpudx %s on %s: %v\n%s", strings.Join(args, " "), fixtures, err, out)
	}
	return out
}

func contains(t *testing.T, out string, want ...string) {
	t.Helper()
	for _, w := range want {
		if !strings.Contains(out, w) {
			t.Errorf("output lacks %q:\n%s", w, out)
		}
	}
}

func TestCommandsHaveHelp(t *testing.T) {
	for _, c := range NewCommands() {
		if c.Short == "" || c.Example == "" || c.Long == "" || c.GroupID != app.GroupGPU || c.RunE == nil {
			t.Errorf("%s: incomplete help or group", c.Name())
		}
	}
}

func TestStatus(t *testing.T) {
	out := mustRun(t, vast, "status")
	contains(t, out, "2× NVIDIA A100-SXM4-80GB", "driver 570.172.08", "in a container",
		"✓ both GPUs computing (100% util, 333-389 W of 400 W)", "GPU-bf8b2e46", "compute",
		"HOST PID", "3340155", "(not visible here)", "gpudx procs")
	if strings.Contains(out, "⚠") || strings.Contains(out, "✗") {
		t.Errorf("healthy box should have no warnings:\n%s", out)
	}

	out = mustRun(t, dgx, "status")
	contains(t, out, "✗ GPU 5 idle while 7 peers spin at 100% util", "ODD", "spin?",
		"py-spy dump --pid 48216", "python3 -u train.py")
	if i, j := strings.Index(out, "GPU 5 idle"), strings.Index(out, "│ GPU "); i < 0 || j < 0 || i > j {
		t.Errorf("the finding must come before the table")
	}

	out = mustRun(t, v100, "status", "--wide")
	contains(t, out, "4× Tesla V100-PCIE-32GB", "uncorrectable ECC errors", "PCIe x8", "PWR-LIM", "THERMAL",
		"Details", "Gen3 x8 (max x16)", "retired 0+1 pending", "HW thermal", "SW power cap", "nvidia-smi -i 1 -pl 250")

	out = mustRun(t, hgx, "status")
	contains(t, out, "GPU 2: HBM row remap pending", "GPU 6: NVLinks inactive", "NVL 16/18", "REMAP", "NVL-ERR")
}

func TestStatusJSON(t *testing.T) {
	out := mustRun(t, dgx, "status", "--json")
	var rep StatusReport
	if err := json.Unmarshal([]byte(out), &rep); err != nil {
		t.Fatalf("json: %v\n%s", err, out)
	}
	if len(rep.GPUs) != 8 || rep.GPUs[5].Activity.Activity != "idle" || rep.GPUs[0].Activity.Activity != "spin?" {
		t.Errorf("gpus: %+v", rep.GPUs)
	}
	if rep.Findings[0].Code != "odd-one-out" || len(rep.Processes) != 8 || !rep.Processes[5].Visible {
		t.Errorf("findings/procs: %+v %+v", rep.Findings, rep.Processes)
	}
	var raw map[string]any
	_ = json.Unmarshal([]byte(out), &raw)
	g0 := raw["gpus"].([]any)[0].(map[string]any)
	if g0["uuid"] == nil || g0["activity"].(map[string]any)["level"] != "warn" {
		t.Errorf("flattened GPU fields / level word missing: %v", g0)
	}
}

func TestStatusNoFixture(t *testing.T) {
	out, err := run(t, t.TempDir(), "status")
	var ee cli.ExitError
	if !errors.As(err, &ee) || ee.Code != 2 {
		t.Fatalf("want exit 2, got %v", err)
	}
	contains(t, out, "✗ no recorded fixture", "GPUDX_RECORD")
}

func TestTop(t *testing.T) {
	out := mustRun(t, dgx, "top", "--count", "2", "--interval", "100ms")
	contains(t, out, "gpudx top · 8 GPUs", "frame 1/2", "frame 2/2", "spin?", "idle", "util history",
		"GPU 5 idle while 7 peers spin")
	if strings.Contains(out, "\033[") {
		t.Errorf("no escape codes when not a TTY")
	}
	out = mustRun(t, vast, "top", "--count", "2", "--interval", "100ms", "--json")
	lines := strings.Split(strings.TrimSpace(out), "\n")
	if len(lines) != 2 {
		t.Fatalf("want 2 NDJSON lines, got %d:\n%s", len(lines), out)
	}
	for _, l := range lines {
		var fr TopFrame
		if err := json.Unmarshal([]byte(l), &fr); err != nil || len(fr.GPUs) != 2 || fr.GPUs[1].Activity.Activity != "compute" || fr.GPUs[0].Procs != 1 {
			t.Errorf("frame %v: %+v", err, fr)
		}
	}
}

func TestTopo(t *testing.T) {
	out := mustRun(t, vast, "topo")
	contains(t, out, "✓ GPU0↔GPU1 connected by NVLink (NV12", "0-37,76-113", "NV#")
	out = mustRun(t, dgx, "topo")
	contains(t, out, "all 28 GPU pairs connected by NVLink", "GPUs 0-3 on NUMA 0, GPUs 4-7 on NUMA 1",
		"every NIC (4) shares a PCIe switch", "mlx5_3", "GPUs 6-7", "PXB")
	out = mustRun(t, v100, "topo")
	contains(t, out, "⚠ 4 GPU pairs cross CPU sockets (SYS)", "PIX", "mlx5_0")
	if strings.Contains(out, "DEVICE") {
		t.Errorf("old-style NIC names need no DEVICE column")
	}
	var rep TopoReport
	if err := json.Unmarshal([]byte(mustRun(t, hgx, "topo", "--json")), &rep); err != nil || len(rep.NICs) != 8 || rep.NICs[3].Via != "PIX" {
		t.Errorf("topo json %v %+v", err, rep.NICs)
	}
}

func TestNVLink(t *testing.T) {
	out := mustRun(t, vast, "nvlink")
	contains(t, out, "✓ all 24 NVLinks up on 2 GPUs (12 × 25 GB/s = 300 GB/s each way per GPU), no errors", "12/12 up", "TX TOTAL")
	if strings.Contains(out, "Links needing attention") {
		t.Errorf("healthy: no per-link table")
	}
	out = mustRun(t, vast, "nvlink", "--all")
	if n := strings.Count(out, "│ up "); n != 24 {
		t.Errorf("--all should list 24 links, got %d", n)
	}
	out = mustRun(t, hgx, "nvlink")
	contains(t, out, "GPU 6: NVLinks inactive", "1287 CRC", "Links needing attention", "inactive", "16/18 up", "478 GB/s")
	out = mustRun(t, v100, "nvlink")
	contains(t, out, "no NVLink on these GPUs")
	out = mustRun(t, vast, "nvlink", "--watch", "--count", "1", "--interval", "100ms")
	contains(t, out, "gpudx nvlink --watch", "replaying fixtures", "300 GB/s")
	var rep NVLinkReport
	if err := json.Unmarshal([]byte(mustRun(t, hgx, "nvlink", "--json")), &rep); err != nil || len(rep.GPUs) != 8 {
		t.Errorf("nvlink json %v", err)
	}
	out = mustRun(t, vast, "nvlink", "--watch", "--count", "1", "--interval", "100ms", "--json")
	var fr NVLinkFrame
	if err := json.Unmarshal([]byte(out), &fr); err != nil || len(fr.GPUs) != 2 || fr.GPUs[0].MaxGBs != 300 {
		t.Errorf("watch json %v %+v", err, fr)
	}
}

func TestWatchFindingsLive(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", "")
	busyQuiet := []NVLinkRate{{Index: 0, UtilPct: 100, MaxGBs: 300}, {Index: 1, UtilPct: 100, MaxGBs: 300}}
	if f := watchFindings(busyQuiet, 5); f[0].Code != "nvlink-quiet" || f[0].Level != ui.Warn || !strings.Contains(f[0].Hint, "gpudx logs transport") {
		t.Errorf("busy but quiet: %+v", f)
	}
	moving := []NVLinkRate{{Index: 0, UtilPct: 100, TxGBs: 90, RxGBs: 88, TxTotalGB: 450, RxTotalGB: 440}, {Index: 1, UtilPct: 100, TxGBs: 89, RxGBs: 90, TxTotalGB: 445, RxTotalGB: 450}}
	if f := watchFindings(moving, 5); f[0].Code != "nvlink-traffic" || f[0].Level != ui.Good {
		t.Errorf("moving: %+v", f)
	}
	idle := []NVLinkRate{{Index: 0, UtilPct: 0}, {Index: 1, UtilPct: math.NaN()}}
	if f := watchFindings(idle, 5); f[0].Code != "nvlink-idle" {
		t.Errorf("idle: %+v", f)
	}
	if r := rate(1e6, 1); math.Abs(r-1.024) > 1e-9 {
		t.Errorf("rate %v", r)
	}
	if r := rate(-5, 1); r != 0 {
		t.Errorf("counter reset should read 0: %v", r)
	}
}

func TestProcs(t *testing.T) {
	out := mustRun(t, vast, "procs")
	contains(t, out, "nvidia-smi reports host PIDs (3340155, 3340156) that do not exist in this container",
		"private cgroup namespace", "no local process has RANK/LOCAL_RANK")
	out = mustRun(t, dgx, "procs")
	contains(t, out, "✓ 8 of 8 ranks run on this node (ranks 0-7)", "+2 workers", "48216", "SMI PID")
	if strings.Contains(out, "share GPU") || strings.Contains(out, "holds no GPU memory") {
		t.Errorf("workers must be folded into their rank:\n%s", out)
	}
	out = mustRun(t, hgx, "procs")
	contains(t, out, "8 of 16 ranks run on this node (ranks 8-15): a multi-node job", "2381400≈", "1762", "/.dockerenv")

	var rep ProcsReport
	if err := json.Unmarshal([]byte(mustRun(t, hgx, "procs", "--json")), &rep); err != nil {
		t.Fatal(err)
	}
	r := rep.Ranks[5]
	if !rep.PIDsHidden || len(rep.Ranks) != 8 || r.Rank != 13 || r.PID != 1767 || r.HostPID != 2381405 || r.Match != "by GPU" || r.GPU != 5 || r.GPUSource != "LOCAL_RANK" {
		t.Errorf("hgx rank row: %+v", r)
	}
	if err := json.Unmarshal([]byte(mustRun(t, dgx, "procs", "--json")), &rep); err != nil {
		t.Fatal(err)
	}
	if r := rep.Ranks[5]; r.HostPID != 48216 || r.Match != "same pid" || r.GPUSource != "nvidia-smi" || len(r.Workers) != 2 {
		t.Errorf("dgx rank 5: %+v", r)
	}
	for _, kv := range rep.Ranks[0].Env {
		if strings.HasPrefix(kv, "PATH=") || strings.HasPrefix(kv, "HOME=") {
			t.Errorf("only rank-related env vars may be kept: %s", kv)
		}
	}
}

func TestGPUFromEnv(t *testing.T) {
	n := &smi.Node{GPUs: []smi.GPU{{Index: 0, UUID: "GPU-aaa"}, {Index: 1, UUID: "GPU-bbb"}, {Index: 2, UUID: "GPU-ccc"}, {Index: 3, UUID: "GPU-ddd"}}}
	cases := []struct {
		env  map[string]string
		gpu  int
		from string
	}{
		{map[string]string{"LOCAL_RANK": "2"}, 2, "LOCAL_RANK"},
		{map[string]string{"LOCAL_RANK": "1", "CUDA_VISIBLE_DEVICES": "2,3"}, 3, "CUDA_VISIBLE_DEVICES"},
		{map[string]string{"LOCAL_RANK": "0", "CUDA_VISIBLE_DEVICES": "3"}, 3, "CUDA_VISIBLE_DEVICES"},
		{map[string]string{"CUDA_VISIBLE_DEVICES": "GPU-ccc"}, 2, "CUDA_VISIBLE_DEVICES"},
		{map[string]string{"CUDA_VISIBLE_DEVICES": "MIG-xyz"}, -1, ""},
		{map[string]string{"LOCAL_RANK": "9"}, -1, ""},
		{map[string]string{}, -1, ""},
	}
	for _, c := range cases {
		g, from := gpuFromEnv(&procInfo{Env: c.env}, n)
		if g != c.gpu || from != c.from {
			t.Errorf("%v: got %d %q want %d %q", c.env, g, from, c.gpu, c.from)
		}
	}
}

func TestWrapAndFormat(t *testing.T) {
	ls := wrap("one two three four five six seven eight nine ten eleven twelve", 20)
	for _, l := range ls {
		if len(l) > 20 {
			t.Errorf("line too long: %q", l)
		}
	}
	if strings.Join(ls, " ") != "one two three four five six seven eight nine ten eleven twelve" {
		t.Errorf("wrap lost words: %v", ls)
	}
	if memCell(4277, 81920) != "4.2/80 GiB" || gbs(478.116) != "478 GB/s" || gbs(26.562) != "26.6 GB/s" || trimFloat(25) != "25" {
		t.Errorf("format: %s %s %s", memCell(4277, 81920), gbs(478.116), gbs(26.562))
	}
	if modelSummary([]string{"A", "A", "B"}) != "2× A + 1× B" {
		t.Errorf("model summary")
	}
}

// Odd nvidia-smi output must render (or degrade with an explanation), never panic.
func TestOddOutputNoPanic(t *testing.T) {
	dir := t.TempDir()
	xml := `<?xml version="1.0" ?>
<nvidia_smi_log>
	<driver_version>535.104.12</driver_version>
	<gpu id="00000000:19:00.0">
		<product_name>NVIDIA H100 80GB HBM3</product_name>
		<persistence_mode>Enabled</persistence_mode>
		<mig_mode><current_mig>Enabled</current_mig><pending_mig>Enabled</pending_mig></mig_mode>
		<uuid>GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee</uuid>
		<utilization><gpu_util>N/A</gpu_util></utilization>
		<gpu_power_readings><power_draw>[Not Supported]</power_draw></gpu_power_readings>
		<processes></processes>
	</gpu>
	<gpu id="00000000:2A:00.0">
		<product_name>NVIDIA H100 80GB HBM3</product_name>
	</gpu>
</nvidia_smi_log>`
	write := func(name, s string) {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(s), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("nvidia-smi__-q_-x.txt", xml)
	write(runx.FixtureName("nvidia-smi", []string{"--query-gpu=" + smi.QueryFields, "--format=csv,noheader,nounits"}),
		"0, GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee, [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A]\n")
	for _, args := range [][]string{{"status", "--wide"}, {"status", "--json"}, {"procs"}, {"top", "--count", "1", "--interval", "100ms"}} {
		out, err := run(t, dir, args...)
		if err != nil {
			t.Errorf("%v: %v\n%s", args, err, out)
		}
	}
	out, _ := run(t, dir, "status")
	contains(t, out, "MIG", "unknown", "n/a")
	// No topo / nvlink fixtures: explained failure, exit 2.
	for _, args := range [][]string{{"topo"}, {"nvlink"}, {"nvlink", "--watch", "--count", "1"}} {
		out, err := run(t, dir, args...)
		var ee cli.ExitError
		if !errors.As(err, &ee) || !strings.Contains(out, "no recorded fixture") {
			t.Errorf("%v: want explained exit, got %v\n%s", args, err, out)
		}
	}
}
