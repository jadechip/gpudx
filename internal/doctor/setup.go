package doctor

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/spf13/cobra"
	"golang.org/x/term"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/cli"
	"github.com/jadechip/gpudx/internal/dcgm"
	"github.com/jadechip/gpudx/internal/health"
	"github.com/jadechip/gpudx/internal/nccltest"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/ui"
)

// Components setup knows how to install.
var Components = []string{CompDCGM, CompNCCLTests, CompPySpy}

// Step is one shell command of a plan.
type Step struct {
	Title   string        `json:"title"`
	Cmd     string        `json:"cmd"`
	Timeout time.Duration `json:"-"`
}

// Plan installs one component.
type Plan struct {
	Component string   `json:"component"`
	Steps     []Step   `json:"steps"`
	Done      string   `json:"already_done,omitempty"` // non-empty: nothing to do, and why
	Blocked   string   `json:"blocked,omitempty"`      // non-empty: cannot be installed here
	Notes     []string `json:"notes,omitempty"`
}

// Options tweak the plans.
type Options struct {
	Reinstall        bool
	NCCLTestsVersion string
	PySpyVersion     string
	InstallDir       string // nccl-tests build root
	Sudo             bool   // prefix privileged steps with sudo
}

// DefaultOptions are the defaults the command uses.
func DefaultOptions() Options {
	return Options{NCCLTestsVersion: "v2.19.7", PySpyVersion: "0.4.3", InstallDir: "/opt/gpudx/nccl-tests"}
}

// host is what plans need to know about the machine.
type host struct {
	*facts
	distro  string // "ubuntu2404"
	arch    string // "x86_64" / "sbsa"
	apt     bool
	dnf     bool
	nvRepo  bool // NVIDIA CUDA repo configured
	systemd bool
	root    bool
	// repoPlanned is set once a plan adds the NVIDIA repository, so later plans skip it.
	repoPlanned bool
}

func newHost(ctx context.Context) *host {
	h := &host{facts: &facts{ctx: ctx}}
	if b, err := runx.ReadFile("/etc/os-release"); err == nil {
		kv := map[string]string{}
		for _, l := range strings.Split(string(b), "\n") {
			if k, v, ok := strings.Cut(l, "="); ok {
				kv[k] = strings.Trim(v, `"`)
			}
		}
		switch kv["ID"] {
		case "ubuntu", "debian":
			h.distro = kv["ID"] + strings.ReplaceAll(kv["VERSION_ID"], ".", "")
		case "rhel", "rocky", "almalinux", "centos":
			h.distro = "rhel" + strings.SplitN(kv["VERSION_ID"], ".", 2)[0]
		}
	}
	h.arch = "x86_64"
	if res, err := runx.Run(ctx, "uname", "-m"); err == nil && strings.TrimSpace(res.Stdout) == "aarch64" {
		h.arch = "sbsa"
	}
	h.apt, h.dnf = h.has("apt-get"), h.has("dnf")
	if h.apt {
		res, _ := runx.Run(ctx, "grep", "-rls", "developer.download.nvidia.com/compute/cuda/repos", "/etc/apt/sources.list", "/etc/apt/sources.list.d")
		h.nvRepo = strings.TrimSpace(res.Stdout) != ""
	}
	h.systemd = exists("/run/systemd/system")
	if res, err := runx.Run(ctx, "id", "-u"); err == nil {
		h.root = strings.TrimSpace(res.Stdout) == "0"
	}
	return h
}

// repoStep adds NVIDIA's CUDA package repository when it is missing.
func (h *host) repoStep() (Step, bool, error) {
	s, need, err := h.repoStep1()
	if need {
		h.repoPlanned = true
	}
	return s, need, err
}

func (h *host) repoStep1() (Step, bool, error) {
	if h.repoPlanned {
		return Step{}, false, nil
	}
	if h.apt {
		if h.nvRepo {
			return Step{}, false, nil
		}
		if h.distro == "" {
			return Step{}, false, errors.New("unknown distribution: add NVIDIA's CUDA apt repository by hand")
		}
		url := fmt.Sprintf("https://developer.download.nvidia.com/compute/cuda/repos/%s/%s/cuda-keyring_1.1-1_all.deb", h.distro, h.arch)
		return Step{Title: "Add NVIDIA's CUDA apt repository (" + h.distro + "/" + h.arch + ")",
			Cmd:     "curl -fsSL -o /tmp/cuda-keyring.deb " + url + " && dpkg -i /tmp/cuda-keyring.deb && rm -f /tmp/cuda-keyring.deb && apt-get update",
			Timeout: 5 * time.Minute}, true, nil
	}
	if h.dnf {
		if !strings.HasPrefix(h.distro, "rhel") {
			return Step{}, false, errors.New("unknown distribution: add NVIDIA's CUDA repository by hand")
		}
		return Step{Title: "Add NVIDIA's CUDA dnf repository",
			Cmd:     fmt.Sprintf("dnf config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/%s/%s/cuda-%s.repo", h.distro, h.arch, h.distro),
			Timeout: 5 * time.Minute}, true, nil
	}
	return Step{}, false, errors.New("no apt-get or dnf: install packages by hand")
}

func (h *host) install(pkgs ...string) string {
	if h.apt {
		return "DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends " + strings.Join(pkgs, " ")
	}
	return "dnf install -y " + strings.Join(pkgs, " ")
}

// PlanDCGM installs DCGM 4 with its profiling module, starts nv-hostengine and enables
// health watches.
func PlanDCGM(h *host, o Options) Plan {
	p := Plan{Component: CompDCGM}
	major := h.cudaMajor()
	prof := dcgmProfilingPkgs(major)
	installed := h.has("dcgmi")
	_, discErr := h.discovery()
	running := discErr == nil
	watchesOn := false
	if running {
		if ws, err := dcgm.HealthWatches(h.ctx); err == nil && dcgm.WatchesOn(ws) > 0 {
			watchesOn = true
		}
	}
	// nil when there is no dpkg/rpm to ask, or when profiling already works (e.g. DCGM
	// came from a container image rather than packages).
	missingProf, _ := h.missingPkgs(prof...)
	if len(missingProf) > 0 && running {
		if ok, _ := dcgm.ProfilingStatus(h.ctx); ok {
			missingProf = nil
		}
	}
	if installed && running && watchesOn && len(missingProf) == 0 && !o.Reinstall {
		v, _ := dcgm.Version(h.ctx)
		p.Done = strings.TrimSpace("DCGM " + v + " is installed, nv-hostengine is running and health watches are on")
		return p
	}
	switch {
	case !installed || o.Reinstall:
		if s, need, err := h.repoStep(); err != nil {
			p.Blocked = err.Error()
			return p
		} else if need {
			p.Steps = append(p.Steps, s)
		}
		pkgs := append([]string{"datacenter-gpu-manager-4-core", "datacenter-gpu-manager-4-cuda" + major}, prof...)
		p.Steps = append(p.Steps,
			Step{Title: "Install DCGM 4 for CUDA " + major + ", with its profiling module (never touches the driver)",
				Cmd: h.install(pkgs...), Timeout: 15 * time.Minute},
			Step{Title: "Refresh the shared-library cache (so libdcgm.so.4 is found)", Cmd: "ldconfig", Timeout: time.Minute})
		if h.cuda() == "" {
			p.Notes = append(p.Notes, "driver CUDA version unknown; assumed CUDA 12 packages")
		}
		p.Notes = append(p.Notes, profNote(prof))
	case len(missingProf) > 0:
		p.Steps = append(p.Steps,
			Step{Title: "Install DCGM's profiling module (SM / tensor activity: tells compute from NCCL spinning)",
				Cmd: h.install(missingProf...), Timeout: 15 * time.Minute},
			Step{Title: "Refresh the shared-library cache", Cmd: "ldconfig", Timeout: time.Minute})
		p.Notes = append(p.Notes, profNote(missingProf))
	}
	// A running engine only loads newly installed modules after a restart.
	restart := running && (o.Reinstall || len(missingProf) > 0)
	engine := h.path("nv-hostengine")
	if engine == "" {
		engine = "/usr/bin/nv-hostengine"
	}
	switch {
	case restart:
		p.Steps = append(p.Steps, Step{Title: "Restart nv-hostengine (it loads its modules at start-up)", Cmd: restartEngineCmd(h.facts), Timeout: 2 * time.Minute})
	case running: // already up
	case h.systemd:
		p.Steps = append(p.Steps, Step{Title: "Start nv-hostengine with systemd", Cmd: "systemctl enable --now nvidia-dcgm", Timeout: 2 * time.Minute})
	case h.has("supervisorctl") && exists("/etc/supervisor/conf.d"):
		conf := fmt.Sprintf(`[program:nv-hostengine]\ncommand=%s -n -b 127.0.0.1 -p 5555\nautostart=true\nautorestart=true\nredirect_stderr=true\nstdout_logfile=/var/log/nv-hostengine.log\n`, engine)
		p.Steps = append(p.Steps, Step{Title: "Run nv-hostengine under supervisor (no systemd here)",
			Cmd:     "printf '" + conf + "' > /etc/supervisor/conf.d/nv-hostengine.conf && supervisorctl reread && supervisorctl update",
			Timeout: 2 * time.Minute})
	default:
		p.Steps = append(p.Steps, Step{Title: "Start nv-hostengine as a daemon (no systemd or supervisor: it will not survive a restart)",
			Cmd: engine + " -b 127.0.0.1", Timeout: time.Minute})
	}
	if !running || restart {
		p.Steps = append(p.Steps, Step{Title: "Wait for the host engine to answer",
			Cmd:     `for i in $(seq 1 30); do dcgmi discovery -l >/dev/null 2>&1 && exit 0; sleep 1; done; echo "nv-hostengine did not come up" >&2; exit 1`,
			Timeout: time.Minute})
	}
	p.Steps = append(p.Steps, Step{Title: "Enable all health watches (DCGM records incidents from now on)", Cmd: "dcgmi health -s a", Timeout: time.Minute})
	if h.restricted() {
		p.Notes = append(p.Notes, "profiling metrics (SM / tensor activity) will stay unavailable: the container lacks CAP_SYS_ADMIN")
	}
	return p
}

func profNote(pkgs []string) string {
	return "the profiling module comes from DCGM's proprietary packages (" + strings.Join(pkgs, ", ") + "), under NVIDIA's license"
}

// PlanNCCLTests builds nccl-tests against the NCCL PyTorch uses (or the system NCCL).
func PlanNCCLTests(h *host, o Options) Plan {
	p := Plan{Component: CompNCCLTests}
	if inst := nccltest.Installed(); len(inst) > 0 && !o.Reinstall {
		p.Done = fmt.Sprintf("nccl-tests is installed (%s); --reinstall rebuilds it", inst["all_reduce"])
		if inst["all_reduce"] == "" {
			p.Done = "nccl-tests is installed; --reinstall rebuilds it"
		}
		return p
	}
	rows, err := h.gpus()
	if err != nil {
		p.Blocked = "nvidia-smi does not work: " + shortErr(err)
		return p
	}
	d := o.InstallDir
	src, build := d+"/src", d+"/src/build"

	// Which NCCL: the PyTorch wheel's (same NCCL as the training job), else the system's.
	var wheel *NCCLLib
	var sys *NCCLLib
	major := majorOf(h.cudaMajor())
	for _, l := range h.ncclLibs() {
		l := l
		switch {
		case l.Source == "PyTorch wheel" && wheel == nil && (majorOf(l.CUDA) <= major || major == 0):
			wheel = &l
		case l.Source == "system":
			sys = &l
		}
	}
	needRepo := false
	ncclHome := ""
	switch {
	case wheel != nil:
		ncclHome = d + "/nccl"
		p.Notes = append(p.Notes, fmt.Sprintf("builds against PyTorch's NCCL %s (%s), so the benchmark and your jobs use the same library", wheel.Version, wheel.Dir))
	case sys != nil && sys.Dev && (sys.CUDA == "" || majorOf(sys.CUDA) <= major):
		ncclHome = "/usr"
		p.Notes = append(p.Notes, fmt.Sprintf("builds against the system NCCL %s (no PyTorch wheel NCCL found)", sys.Version))
	default:
		needRepo = true
		ncclHome = "/usr"
	}

	nvcc := h.toolkit()
	cudaHome := nvcc.Home
	if nvcc.Path == "" {
		needRepo = true
	}
	if needRepo {
		if s, need, err := h.repoStep(); err != nil {
			p.Blocked = err.Error()
			return p
		} else if need {
			p.Steps = append(p.Steps, s)
		}
	}
	cv := h.cuda()
	if cv == "" {
		cv = "12.8"
		p.Notes = append(p.Notes, "driver CUDA version unknown; assumed 12.8")
	}
	dashed := strings.ReplaceAll(cv, ".", "-")
	if nvcc.Path == "" {
		cudaHome = "/usr/local/cuda-" + cv
		p.Steps = append(p.Steps, Step{Title: "Install the CUDA " + cv + " compiler (nvcc) matching the driver",
			Cmd: h.install("cuda-nvcc-"+dashed, "cuda-cudart-dev-"+dashed), Timeout: 15 * time.Minute})
	}
	if wheel == nil && ncclHome == "/usr" && (sys == nil || !sys.Dev || (sys.CUDA != "" && majorOf(sys.CUDA) > major)) {
		if !h.apt {
			p.Blocked = "no NCCL development files and no apt-get: pip install torch (bundles NCCL) or install libnccl-devel for CUDA " + cv
			return p
		}
		p.Steps = append(p.Steps, Step{Title: "Install NCCL built for CUDA " + cv,
			Cmd: fmt.Sprintf(`V=$(apt-cache madison libnccl-dev | awk '{print $3}' | grep -m1 '+cuda%s$'); [ -n "$V" ] || { echo "no libnccl-dev for CUDA %s in the apt repositories" >&2; exit 1; }; `+
				h.install(`libnccl2="$V"`, `libnccl-dev="$V"`), cv, cv),
			Timeout: 10 * time.Minute})
	}

	// Source
	fetch := fmt.Sprintf("git clone -q --depth 1 --branch %s https://github.com/NVIDIA/nccl-tests.git %s", o.NCCLTestsVersion, src)
	if !h.has("git") {
		fetch = fmt.Sprintf("curl -fsSL https://github.com/NVIDIA/nccl-tests/archive/refs/tags/%s.tar.gz | tar -xz -C %s && mv %s/nccl-tests-* %s", o.NCCLTestsVersion, d, d, src)
	}
	p.Steps = append(p.Steps, Step{Title: "Fetch nccl-tests " + o.NCCLTestsVersion,
		Cmd: fmt.Sprintf("rm -rf %s && mkdir -p %s && %s", d, d, fetch), Timeout: 5 * time.Minute})
	if wheel != nil {
		p.Steps = append(p.Steps, Step{Title: "Give the wheel's NCCL the layout make expects (include/ and lib/libnccl.so)",
			Cmd: fmt.Sprintf("mkdir -p %s/lib && ln -sfn %s/include %s/include && ln -sf %s %s/lib/libnccl.so", ncclHome, wheel.Dir, ncclHome, wheel.Lib, ncclHome)})
	}
	gencode := gencodes(rows)
	p.Steps = append(p.Steps, Step{Title: "Build (single process, no MPI; about a minute)",
		Cmd:     fmt.Sprintf(`make -C %s -j"$(nproc)" MPI=0 CUDA_HOME=%s NCCL_HOME=%s NVCC_GENCODE="%s" src.build`, src, cudaHome, ncclHome, gencode),
		Timeout: 30 * time.Minute})
	bins := make([]string, len(nccltest.Ops))
	for i, op := range nccltest.Ops {
		bins[i] = nccltest.Binary(op)
	}
	if wheel != nil {
		libdir := wheel.Dir + "/lib"
		p.Steps = append(p.Steps, Step{Title: "Install wrappers in /usr/local/bin that load PyTorch's NCCL first",
			Cmd: fmt.Sprintf(`for t in %s; do printf '#!/bin/sh\n# nccl-tests built by gpudx against the PyTorch wheel NCCL\nexport LD_LIBRARY_PATH=%s${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\nexec %s/%%s "$@"\n' "$t" > /usr/local/bin/$t && chmod 755 /usr/local/bin/$t; done`,
				strings.Join(bins, " "), libdir, build)})
		p.Notes = append(p.Notes, "wrappers (not an ld.so.conf entry) make sure the wheel's NCCL wins over any system libnccl; a system NCCL built for a newer CUDA than the driver fails with \"unhandled cuda error\"")
	} else {
		p.Steps = append(p.Steps, Step{Title: "Link the binaries into /usr/local/bin",
			Cmd: fmt.Sprintf("for t in %s; do ln -sf %s/$t /usr/local/bin/$t; done", strings.Join(bins, " "), build)})
	}
	p.Steps = append(p.Steps, Step{Title: fmt.Sprintf("Smoke test: one 64 MB all-reduce on %d GPU(s) (uses the GPUs for a few seconds)", len(rows)),
		Cmd: fmt.Sprintf("all_reduce_perf -b 64M -e 64M -g %d", len(rows)), Timeout: 5 * time.Minute})
	return p
}

// gencodes builds NVCC_GENCODE for the GPUs present ("8.0" -> compute_80/sm_80).
func gencodes(rows []health.Row) string {
	var ccs []string
	for _, r := range rows {
		cc := strings.ReplaceAll(r["compute_cap"], ".", "")
		if cc != "" && !containsStr(ccs, cc) {
			ccs = append(ccs, cc)
		}
	}
	if len(ccs) == 0 {
		ccs = []string{"80", "90"} // A100 and H100 when the GPU cannot be asked
	}
	sort.Strings(ccs)
	var parts []string
	for _, cc := range ccs {
		parts = append(parts, fmt.Sprintf("-gencode=arch=compute_%s,code=sm_%s", cc, cc))
	}
	return strings.Join(parts, " ")
}

// PlanPySpy installs py-spy into the PyTorch venv (uv or pip) or from the release wheel.
func PlanPySpy(h *host, o Options) Plan {
	p := Plan{Component: CompPySpy}
	if path := h.path("py-spy"); path != "" && !o.Reinstall {
		p.Done = "py-spy is installed (" + path + ")"
		return p
	}
	venv := ""
	for _, l := range h.ncclLibs() {
		if l.Venv != "" {
			venv = l.Venv // the venv that has PyTorch's NCCL is PyTorch's venv
			break
		}
	}
	link := ""
	if venv != "" {
		link = " && ln -sf " + venv + "/bin/py-spy /usr/local/bin/py-spy"
	}
	switch {
	case venv != "" && h.has("uv"):
		p.Steps = append(p.Steps, Step{Title: "Install py-spy into " + venv + " with uv, and put it on PATH",
			Cmd: "uv pip install --python " + venv + "/bin/python py-spy" + link, Timeout: 5 * time.Minute})
	case venv != "":
		p.Steps = append(p.Steps, Step{Title: "Install py-spy into " + venv + " with pip, and put it on PATH",
			Cmd: venv + "/bin/python -m pip install py-spy" + link, Timeout: 5 * time.Minute})
	default:
		plat := "manylinux1_x86_64.manylinux_2_5_x86_64"
		if h.arch == "sbsa" {
			plat = "manylinux2014_aarch64.manylinux_2_17_aarch64"
		}
		v := o.PySpyVersion
		whl := fmt.Sprintf("py_spy-%s-py2.py3-none-%s.whl", v, plat)
		p.Steps = append(p.Steps, Step{Title: "Download the py-spy " + v + " release and install its binary to /usr/local/bin",
			Cmd: fmt.Sprintf(`curl -fsSL -o /tmp/%s https://github.com/benfred/py-spy/releases/download/v%s/%s && python3 -c "import zipfile; open('/usr/local/bin/py-spy','wb').write(zipfile.ZipFile('/tmp/%s').read('py_spy-%s.data/scripts/py-spy'))" && chmod 755 /usr/local/bin/py-spy && rm -f /tmp/%s`,
				whl, v, whl, whl, v, whl),
			Timeout: 5 * time.Minute})
	}
	p.Steps = append(p.Steps, Step{Title: "Check it runs", Cmd: "py-spy --version", Timeout: time.Minute})
	if caps, err := h.capEff(); err == nil && !hasCap(caps, capSysPtrace) {
		p.Notes = append(p.Notes, "without CAP_SYS_PTRACE (and ptrace_scope=1) py-spy can only attach to processes it starts; see gpudx doctor")
	}
	return p
}

// BuildPlans plans the given components.
func BuildPlans(ctx context.Context, comps []string, o Options) ([]Plan, *host) {
	h := newHost(ctx)
	var plans []Plan
	for _, c := range comps {
		switch c {
		case CompDCGM:
			plans = append(plans, PlanDCGM(h, o))
		case CompNCCLTests:
			plans = append(plans, PlanNCCLTests(h, o))
		case CompPySpy:
			plans = append(plans, PlanPySpy(h, o))
		}
	}
	return plans, h
}

// SetupReport is the JSON output of gpudx setup.
type SetupReport struct {
	Plans   []Plan `json:"plans"`
	DryRun  bool   `json:"dry_run"`
	Applied bool   `json:"applied"`
	Sudo    bool   `json:"sudo"`
	Error   string `json:"error,omitempty"`
}

// NewSetupCommand returns `gpudx setup`.
func NewSetupCommand() *cobra.Command {
	var dry, yes bool
	o := DefaultOptions()
	cmd := &cobra.Command{
		Use:   "setup [COMPONENT...]",
		Short: "Install what doctor found missing: DCGM, nccl-tests, py-spy",
		Long: `Installs debugging and benchmarking tools on this node. Components:

  dcgm        DCGM 4 (datacenter-gpu-manager-4-core + -cuda<N> matching the driver, and
              the -proprietary packages with the profiling module), adding NVIDIA's CUDA
              package repository if needed; starts nv-hostengine (systemd, else supervisor,
              else as a daemon) and enables health watches
  nccl-tests  builds NVIDIA's nccl-tests against the NCCL your PyTorch uses (or the system
              NCCL), for this node's GPU architecture, into /opt/gpudx/nccl-tests, and puts
              all_reduce_perf & co. in /usr/local/bin
  py-spy      into PyTorch's virtualenv (uv or pip), else the release binary

It prints a numbered plan with the exact commands first and asks before running anything
(--yes skips the question, --dry-run only prints). With no components it offers whatever
gpudx doctor reports missing. Never installs or changes the GPU driver.`,
		Example: `  gpudx setup                       # offer what doctor says is missing
  gpudx setup nccl-tests --dry-run  # just show the plan
  gpudx setup dcgm py-spy --yes     # install without asking`,
		GroupID:   app.GroupSetup,
		ValidArgs: Components,
		RunE: func(cmd *cobra.Command, args []string) error {
			ctx := cmd.Context()
			comps := args
			for _, c := range comps {
				if !containsStr(Components, c) {
					return fmt.Errorf("unknown component %q (choose from: %s)", c, strings.Join(Components, ", "))
				}
			}
			if len(comps) == 0 {
				checks := Run(ctx)
				comps = MissingComponents(checks)
				if len(comps) == 0 {
					if app.Opts.JSON {
						return ui.JSON(SetupReport{DryRun: dry})
					}
					ui.Finding(ui.Good, "Nothing to install: doctor found every component (%s) present", strings.Join(Components, ", "))
					if manual := names(checks, ui.Warn); manual != "" {
						ui.Printf("  %s\n", ui.Dim("remaining warnings need changes outside this tool: "+manual))
						ui.Hint("gpudx doctor     for the fixes")
					}
					return nil
				}
				if !app.Opts.JSON {
					ui.Finding(ui.Info, "gpudx doctor reports missing: %s", strings.Join(comps, ", "))
				}
			}
			if runx.Replaying() && !dry {
				dry = true
				if !app.Opts.JSON {
					ui.Printf("%s\n", ui.Dim("(fixture replay: showing the plan only)"))
				}
			}
			plans, h := BuildPlans(ctx, comps, o)
			o.Sudo = !h.root
			rep := SetupReport{Plans: plans, DryRun: dry}
			if o.Sudo && !h.has("sudo") && countSteps(plans) > 0 {
				rep.Error = "these steps need root and sudo is not available"
			}
			rep.Sudo = o.Sudo
			if app.Opts.JSON && (dry || rep.Error != "") {
				return ui.JSON(rep)
			}
			if !app.Opts.JSON {
				RenderPlans(plans, o.Sudo)
			}
			n := countSteps(plans)
			if rep.Error != "" {
				if !app.Opts.JSON {
					ui.Finding(ui.Bad, "%s: run gpudx setup as root", rep.Error)
				}
				return cli.Exit(2)
			}
			if n == 0 || dry {
				if dry && n > 0 && !app.Opts.JSON && !runx.Replaying() {
					ui.Hint("drop --dry-run to run these %d steps", n)
				}
				return nil
			}
			if !yes {
				if !term.IsTerminal(int(os.Stdin.Fd())) {
					ui.Hint("not a terminal: re-run with --yes to apply these %d steps", n)
					return nil
				}
				ui.Printf("\nRun these %d steps? [y/N] ", n)
				ans, _ := bufio.NewReader(os.Stdin).ReadString('\n')
				if a := strings.ToLower(strings.TrimSpace(ans)); a != "y" && a != "yes" {
					ui.Println("Nothing changed.")
					return nil
				}
			}
			err := Apply(ctx, plans, o.Sudo, cmd.Flag("timeout") != nil && cmd.Flag("timeout").Changed)
			rep.Applied = err == nil
			if app.Opts.JSON {
				if err != nil {
					rep.Error = err.Error()
				}
				_ = ui.JSON(rep)
			}
			if err != nil {
				if !app.Opts.JSON {
					ui.Finding(ui.Bad, "%v", err)
					ui.Hint("fix the problem above and re-run; finished steps are safe to repeat")
				}
				return cli.Exit(2)
			}
			if !app.Opts.JSON {
				ui.Finding(ui.Good, "Done.")
				ui.Hint("gpudx doctor     to confirm")
			}
			return nil
		},
	}
	cmd.Flags().BoolVar(&dry, "dry-run", false, "print the plan, change nothing")
	cmd.Flags().BoolVarP(&yes, "yes", "y", false, "do not ask for confirmation")
	cmd.Flags().BoolVar(&o.Reinstall, "reinstall", false, "plan the install even if the component is already present")
	cmd.Flags().StringVar(&o.NCCLTestsVersion, "nccl-tests-version", o.NCCLTestsVersion, "nccl-tests git tag to build")
	return cmd
}

func countSteps(ps []Plan) int {
	n := 0
	for _, p := range ps {
		if p.Blocked == "" && p.Done == "" {
			n += len(p.Steps)
		}
	}
	return n
}

// shellCmd is what actually runs for a step.
func shellCmd(s Step, sudo bool) (string, []string) {
	if sudo {
		return "sudo", []string{"sh", "-c", s.Cmd}
	}
	return "sh", []string{"-c", s.Cmd}
}

// RenderPlans prints the numbered plan.
func RenderPlans(ps []Plan, sudo bool) {
	i := 0
	for _, p := range ps {
		ui.Section("setup " + p.Component)
		switch {
		case p.Blocked != "":
			ui.Finding(ui.Bad, "cannot install here: %s", p.Blocked)
			continue
		case p.Done != "":
			ui.Finding(ui.Good, "%s", p.Done)
			continue
		}
		for _, s := range p.Steps {
			i++
			ui.Printf("%s %s\n", ui.Accent(fmt.Sprintf("%2d.", i)), s.Title)
			cmd := s.Cmd
			if sudo {
				cmd = "sudo sh -c '" + strings.ReplaceAll(cmd, "'", `'\''`) + "'"
			}
			ui.Printf("    %s\n", ui.Dim("$ "+cmd))
		}
		for _, n := range p.Notes {
			ui.Printf("  %s %s\n", ui.Icon(ui.Info), ui.Dim(n))
		}
	}
	if sudo && countSteps(ps) > 0 {
		ui.Printf("\n%s\n", ui.Dim("not running as root: steps run through sudo"))
	}
}

// Apply runs every step in order, printing progress; it stops at the first failure.
func Apply(ctx context.Context, ps []Plan, sudo, userTimeout bool) error {
	total := countSteps(ps)
	i := 0
	for _, p := range ps {
		if p.Blocked != "" || p.Done != "" {
			continue
		}
		for _, s := range p.Steps {
			i++
			ui.Printf("%s %s … ", ui.Accent(fmt.Sprintf("[%d/%d]", i, total)), s.Title)
			name, args := shellCmd(s, sudo)
			t := s.Timeout
			if t == 0 {
				t = 2 * time.Minute
			}
			if userTimeout {
				t = 0
			}
			start := time.Now()
			var res runx.Result
			var err error
			withTimeout(t, func() { res, err = runx.Run(ctx, name, args...) })
			if err != nil {
				ui.Println(ui.C(ui.Bad, "failed"))
				tail := lastLines(res.Stderr+"\n"+res.Stdout, 15)
				for _, l := range tail {
					ui.Printf("    %s\n", ui.Dim(l))
				}
				return fmt.Errorf("setup %s, step %d (%s) failed: %v", p.Component, i, s.Title, err)
			}
			ui.Println(ui.C(ui.Good, "done") + ui.Dim(" ("+ui.Dur(time.Since(start))+")"))
		}
	}
	return nil
}

func lastLines(s string, n int) []string {
	var ls []string
	for _, l := range strings.Split(s, "\n") {
		if strings.TrimSpace(l) != "" {
			ls = append(ls, l)
		}
	}
	if len(ls) > n {
		ls = ls[len(ls)-n:]
	}
	return ls
}

func containsStr(ss []string, s string) bool {
	for _, x := range ss {
		if x == s {
			return true
		}
	}
	return false
}

func withTimeout(d time.Duration, fn func()) {
	if d <= 0 {
		fn()
		return
	}
	old := app.Opts.Timeout
	app.Opts.Timeout = d
	defer func() { app.Opts.Timeout = old }()
	fn()
}
