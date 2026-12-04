package doctor

import (
	"bytes"
	"context"
	"strings"
	"testing"

	"github.com/jadechip/gpudx/internal/ui"
)

func find(t *testing.T, cs []Check, name string) Check {
	t.Helper()
	for _, c := range cs {
		if c.Name == name {
			return c
		}
	}
	t.Fatalf("no check %q in %+v", name, cs)
	return Check{}
}

func TestDoctorNoDCGM(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", "../../testdata/synthetic/no-dcgm")
	cs := Run(context.Background())
	expect := map[string]ui.Level{
		"nvidia-smi":       ui.Good,
		"GPUs":             ui.Good,
		"Persistence mode": ui.Warn,
		"ECC":              ui.Good,
		"NVLink":           ui.Info,
		"Fabric manager":   ui.Info,
		"dcgmi":            ui.Warn,
		"NCCL library":     ui.Warn,
		"nccl-tests":       ui.Warn,
		"PyTorch jobs":     ui.Info,
		"Dump on timeout":  ui.Good,
		"NCCL_DEBUG":       ui.Good,
		"Flight Recorder":  ui.Info,
		"py-spy":           ui.Warn,
		"ptrace":           ui.Good,
		"Kernel log":       ui.Good,
		"Environment":      ui.Info,
		"/dev/shm":         ui.Bad,
		"Locked memory":    ui.Info,
		"RDMA devices":     ui.Info,
	}
	for name, lvl := range expect {
		if c := find(t, cs, name); c.Level != lvl {
			t.Errorf("%s: level %v, want %v (%s)", name, c.Level, lvl, c.Detail)
		}
	}
	if c := find(t, cs, "GPUs"); c.Detail != "2× NVIDIA L40S (sm_89)" {
		t.Errorf("GPUs detail = %q", c.Detail)
	}
	if c := find(t, cs, "NCCL library"); !strings.Contains(c.Explain, "CUDA 13.0") || !strings.Contains(c.Detail, "PyTorch wheel 2.26.2") {
		t.Errorf("NCCL library = %+v", c)
	}
	if c := find(t, cs, "Environment"); c.Detail != "Docker container (no systemd, PID 1 is tini)" {
		t.Errorf("environment = %q", c.Detail)
	}
	if got := strings.Join(MissingComponents(cs), ","); got != "dcgm,nccl-tests,py-spy" {
		t.Errorf("missing = %s", got)
	}
	s := Summarize(cs)
	if s.Problems != 1 {
		t.Errorf("summary = %+v", s)
	}
	// categories come out in order
	last := -1
	for _, c := range cs {
		i := indexOf(Categories, c.Category)
		if i < last {
			t.Fatalf("category order broken at %s", c.Name)
		}
		last = i
	}
	var buf bytes.Buffer
	old := ui.Out
	ui.Out = &buf
	defer func() { ui.Out = old }()
	Render(Report{Checks: cs, Summary: s, Missing: MissingComponents(cs)}, true)
	out := buf.String()
	if !strings.Contains(out, "Not ready: fix /dev/shm first") || !strings.Contains(out, "gpudx setup") {
		t.Fatalf("render:\n%s", out)
	}
}

func TestDoctorVastNeverPanics(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", "../../testdata/vast-a100x2")
	cs := Run(context.Background())
	for _, c := range cs {
		if c.Name == "internal error" {
			t.Fatalf("check panicked: %+v", c)
		}
	}
	// Root without CAP_SYS_ADMIN and no container marker in the cgroup: still a container.
	if c := find(t, cs, "Profiling metrics"); c.Level != ui.Warn || !strings.Contains(c.Detail, "no CAP_SYS_ADMIN") || !strings.Contains(c.Fix, "--cap-add SYS_ADMIN") {
		t.Errorf("profiling = %+v", c)
	}
	if c := find(t, cs, "Environment"); !strings.HasPrefix(c.Detail, "container") {
		t.Errorf("environment = %+v", c)
	}
	if c := find(t, cs, "Health watches"); c.Level != ui.Good || !strings.Contains(c.Detail, "off: SM") {
		t.Errorf("watches = %+v", c)
	}
	if c := find(t, cs, "ptrace"); c.Level != ui.Warn {
		t.Errorf("ptrace (yama 1, no CAP_SYS_PTRACE) = %+v", c)
	}
	if c := find(t, cs, "CAP_SYS_ADMIN"); c.Level != ui.Warn {
		t.Errorf("cap_sys_admin = %+v", c)
	}
	if c := find(t, cs, "/dev/shm"); c.Level != ui.Good {
		t.Errorf("/dev/shm 251G = %+v", c)
	}
}

// The PCIe-only cloud VM from crucible's doctor reports: three former false alarms.
func TestDoctorPCIeVM(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", "../../testdata/synthetic/pcie-vm-a100x2")
	cs := Run(context.Background())
	if s := Summarize(cs); s.Problems != 0 || s.Unknown != 0 {
		t.Errorf("summary = %+v", s)
	}
	// /dev/nvidia-nvswitchctl exists, DCGM sees 0 NVSwitches, fabric state N/A.
	if c := find(t, cs, "Fabric manager"); c.Level != ui.Info {
		t.Errorf("fabric = %+v", c)
	}
	// nvcc 13.4 on a CUDA 13.0 driver: minor-version compatibility.
	if c := find(t, cs, "CUDA toolkit"); c.Level != ui.Good || !strings.Contains(c.Detail, "13.4") {
		t.Errorf("toolkit = %+v", c)
	}
	// DCGM without its -proprietary packages: install them, no container advice.
	if c := find(t, cs, "Profiling metrics"); c.Fix != "gpudx setup dcgm" || c.Component != CompDCGM || !strings.Contains(c.Detail, "not installed") {
		t.Errorf("profiling = %+v", c)
	}
	for _, c := range cs {
		if c.Name == "CAP_SYS_ADMIN" {
			t.Errorf("CAP_SYS_ADMIN checked on a VM: %+v", c)
		}
	}
	p := PlanDCGM(newHost(context.Background()), DefaultOptions())
	var cmds []string
	for _, s := range p.Steps {
		cmds = append(cmds, s.Cmd)
	}
	all := strings.Join(cmds, "\n")
	for _, want := range []string{"datacenter-gpu-manager-4-proprietary datacenter-gpu-manager-4-proprietary-cuda13", "systemctl restart nvidia-dcgm", "dcgmi health -s a"} {
		if !strings.Contains(all, want) {
			t.Errorf("plan lacks %q:\n%s", want, all)
		}
	}
	if strings.Contains(all, "-core") {
		t.Errorf("plan reinstalls DCGM:\n%s", all)
	}
}

func TestNVSwitchDevice(t *testing.T) {
	if !nvswitchDev.MatchString("nvidia-nvswitch3") || nvswitchDev.MatchString("nvidia-nvswitchctl") {
		t.Error("nvswitchDev must count switches, not the control node")
	}
}

func TestDoctorNoGPU(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", t.TempDir())
	cs := Run(context.Background())
	if c := find(t, cs, "nvidia-smi"); c.Level != ui.Bad {
		t.Fatalf("nvidia-smi = %+v", c)
	}
	if c := find(t, cs, "dcgmi"); c.Component != CompDCGM {
		t.Fatalf("dcgmi = %+v", c)
	}
}

func TestEnvChecks(t *testing.T) {
	ws := []Worker{
		{PID: 1, Env: map[string]string{"RANK": "0", "TORCH_FR_BUFFER_SIZE": "0", "TORCH_NCCL_ENABLE_TIMING": "1"}},
		{PID: 2, Env: map[string]string{"RANK": "1", "TORCH_FR_BUFFER_SIZE": "0", "TORCH_NCCL_ENABLE_TIMING": "1"}},
	}
	cs := envChecks(ws)
	if c := find(t, cs, "Flight Recorder"); c.Level != ui.Warn || !strings.Contains(c.Detail, "disabled") {
		t.Errorf("FR = %+v", c)
	}
	if c := find(t, cs, "Dump on timeout"); c.Level != ui.Warn {
		t.Errorf("dump = %+v", c)
	}
	if c := find(t, cs, "NCCL_DEBUG"); c.Level != ui.Warn {
		t.Errorf("nccl_debug = %+v", c)
	}
	if c := find(t, cs, "NCCL timing"); c.Level != ui.Warn {
		t.Errorf("timing = %+v", c)
	}
	ws[1].Env["TORCH_FR_BUFFER_SIZE"] = "2000"
	if c := find(t, envChecks(ws), "Flight Recorder"); !strings.Contains(c.Detail, "differs") {
		t.Errorf("mixed FR = %+v", c)
	}
}

func TestEnvKeepDropsSecrets(t *testing.T) {
	for k, want := range map[string]bool{"RANK": true, "NCCL_DEBUG": true, "TORCH_NCCL_DUMP_ON_TIMEOUT": true,
		"HF_TOKEN": false, "AWS_SECRET_ACCESS_KEY": false, "NCCL_API_KEY": false, "PATH": false} {
		if envKeep(k) != want {
			t.Errorf("envKeep(%s) = %v", k, !want)
		}
	}
}

func TestSetupPlans(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", "../../testdata/synthetic/no-dcgm")
	plans, h := BuildPlans(context.Background(), []string{CompDCGM, CompNCCLTests, CompPySpy}, DefaultOptions())
	if !h.root || h.distro != "ubuntu2204" || h.nvRepo {
		t.Fatalf("host = root %v distro %q repo %v", h.root, h.distro, h.nvRepo)
	}
	all := ""
	repo := 0
	for _, p := range plans {
		if p.Blocked != "" || p.Done != "" {
			t.Fatalf("%s: blocked %q done %q", p.Component, p.Blocked, p.Done)
		}
		for _, s := range p.Steps {
			all += s.Cmd + "\n"
			if strings.Contains(s.Title, "repository") {
				repo++
			}
		}
	}
	if repo != 1 {
		t.Errorf("NVIDIA repository added %d times", repo)
	}
	for _, want := range []string{
		"datacenter-gpu-manager-4-cuda12",
		"cuda-keyring_1.1-1_all.deb",
		"/usr/bin/nv-hostengine -b 127.0.0.1", // no systemd, no supervisor
		"dcgmi health -s a",
		`NVCC_GENCODE="-gencode=arch=compute_89,code=sm_89"`,
		"ln -sf /opt/conda/lib/python3.11/site-packages/nvidia/nccl/lib/libnccl.so.2 /opt/gpudx/nccl-tests/nccl/lib/libnccl.so",
		"export LD_LIBRARY_PATH=/opt/conda/lib/python3.11/site-packages/nvidia/nccl/lib",
		"cuda-nvcc-12-8",
		"/opt/conda/bin/python -m pip install py-spy",
	} {
		if !strings.Contains(all, want) {
			t.Errorf("plan lacks %q:\n%s", want, all)
		}
	}
}

func TestSetupAlreadyDone(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", "../../testdata/vast-a100x2")
	h := newHost(context.Background())
	if p := PlanDCGM(h, DefaultOptions()); p.Done == "" {
		t.Fatalf("DCGM is installed and running on the vast box; plan = %+v", p)
	}
}

func TestParseHuman(t *testing.T) {
	for in, want := range map[string]int64{"251G": 251 << 30, "64M": 64 << 20, "1.5T": 3 << 39, "0": 0} {
		if got := parseHuman(in); got != want {
			t.Errorf("parseHuman(%q) = %d, want %d", in, got, want)
		}
	}
}

func indexOf(ss []string, s string) int {
	for i, x := range ss {
		if x == s {
			return i
		}
	}
	return -1
}

func TestDoctorHealthyA100(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", "../../testdata/synthetic/healthy-a100x2")
	cs := Run(context.Background())
	s := Summarize(cs)
	if s.Problems != 0 || s.Unknown != 0 {
		t.Fatalf("summary = %+v", s)
	}
	if c := find(t, cs, "NVLink"); c.Detail != "24/24 links up (12 per GPU × 25 GB/s)" {
		t.Errorf("nvlink = %q", c.Detail)
	}
	if c := find(t, cs, "CUDA toolkit"); c.Level != ui.Good || !strings.Contains(c.Detail, "12.8") {
		t.Errorf("toolkit = %+v", c)
	}
	if got := strings.Join(MissingComponents(cs), ","); got != "py-spy" {
		t.Errorf("missing = %s", got)
	}
	plans, _ := BuildPlans(context.Background(), []string{CompPySpy}, DefaultOptions())
	if !strings.Contains(plans[0].Steps[0].Cmd, "uv pip install --python /venv/lab/bin/python py-spy") {
		t.Errorf("py-spy plan = %+v", plans[0])
	}
}
