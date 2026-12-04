package doctor

import (
	"path/filepath"
	"regexp"
	"strings"

	"github.com/jadechip/gpudx/internal/runx"
)

// NCCLLib is one NCCL installation.
type NCCLLib struct {
	Source  string `json:"source"`  // "PyTorch wheel" or "system"
	Version string `json:"version"` // "2.29.7"
	CUDA    string `json:"cuda"`    // CUDA it was built for: "12" (wheel) or "13.0" (system package)
	Dir     string `json:"dir"`     // NCCL root with include/ and lib/ (wheel: .../nvidia/nccl)
	Lib     string `json:"lib"`     // the shared library
	Venv    string `json:"venv,omitempty"`
	Dev     bool   `json:"dev"` // headers present (needed to build against it)
}

// wheelGlobs are where pip/uv put the nvidia-nccl-cuXX wheel that PyTorch depends on.
var wheelGlobs = []string{
	"/venv/*/lib/python3*/site-packages/nvidia_nccl_cu*.dist-info",
	"/opt/conda/lib/python3*/site-packages/nvidia_nccl_cu*.dist-info",
	"/opt/conda/envs/*/lib/python3*/site-packages/nvidia_nccl_cu*.dist-info",
	"/usr/local/lib/python3*/dist-packages/nvidia_nccl_cu*.dist-info",
	"/usr/lib/python3/dist-packages/nvidia_nccl_cu*.dist-info",
	"/root/.venv/lib/python3*/site-packages/nvidia_nccl_cu*.dist-info",
}

var distInfoRe = regexp.MustCompile(`nvidia_nccl_cu(\d+)-([0-9][0-9.]*)\.dist-info$`)

func (f *facts) ncclLibs() []NCCLLib {
	f.ncclOnce.Do(func() { f.nccl = findNCCL(f) })
	return f.nccl
}

func findNCCL(f *facts) []NCCLLib {
	var libs []NCCLLib
	res, _ := runx.Run(f.ctx, "sh", "-c", "ls -d "+strings.Join(wheelGlobs, " ")+" 2>/dev/null; true")
	for _, p := range strings.Split(res.Stdout, "\n") {
		p = strings.TrimSpace(p)
		m := distInfoRe.FindStringSubmatch(p)
		if m == nil {
			continue
		}
		site := filepath.Dir(p)
		l := NCCLLib{Source: "PyTorch wheel", Version: m[2], CUDA: m[1], Dir: site + "/nvidia/nccl", Dev: true}
		l.Lib = l.Dir + "/lib/libnccl.so.2"
		if i := strings.Index(site, "/lib/python"); i > 0 {
			l.Venv = site[:i]
		}
		libs = append(libs, l)
	}
	if sys, ok := systemNCCL(f); ok {
		libs = append(libs, sys)
	}
	return libs
}

var (
	ldconfRe = regexp.MustCompile(`libnccl\.so\.2 \(([^)]*)\) => (\S+)`)
	pkgVerRe = regexp.MustCompile(`^([0-9]+\.[0-9]+\.[0-9]+)[^+]*(?:\+cuda([0-9.]+))?`)
	hdrRe    = regexp.MustCompile(`#define NCCL_(MAJOR|MINOR|PATCH)\s+(\d+)`)
)

func systemNCCL(f *facts) (NCCLLib, bool) {
	res, _ := runx.Run(f.ctx, "ldconfig", "-p")
	m := ldconfRe.FindStringSubmatch(res.Stdout)
	if m == nil {
		return NCCLLib{}, false
	}
	l := NCCLLib{Source: "system", Lib: m[2], Dir: "/usr"}
	if r, err := runx.Run(f.ctx, "dpkg-query", "-W", "-f=${Version}", "libnccl2"); err == nil {
		if v := pkgVerRe.FindStringSubmatch(strings.TrimSpace(r.Stdout)); v != nil {
			l.Version, l.CUDA = v[1], v[2]
		}
	} else if r, err := runx.Run(f.ctx, "rpm", "-q", "--qf", "%{VERSION}-%{RELEASE}", "libnccl"); err == nil {
		if v := pkgVerRe.FindStringSubmatch(strings.TrimSpace(r.Stdout)); v != nil {
			l.Version, l.CUDA = v[1], v[2]
		}
	}
	if b, err := runx.ReadFile("/usr/include/nccl.h"); err == nil {
		l.Dev = true
		if l.Version == "" {
			parts := map[string]string{}
			for _, h := range hdrRe.FindAllStringSubmatch(string(b), -1) {
				parts[h[1]] = h[2]
			}
			if parts["MAJOR"] != "" {
				l.Version = parts["MAJOR"] + "." + parts["MINOR"] + "." + parts["PATCH"]
			}
		}
	}
	return l, true
}

// NVCC is the CUDA compiler, if any.
type NVCC struct {
	Path    string `json:"path"`
	Home    string `json:"home"`    // CUDA_HOME, e.g. /usr/local/cuda
	Version string `json:"version"` // "12.8"
}

var nvccRe = regexp.MustCompile(`release ([0-9]+\.[0-9]+)`)

func (f *facts) toolkit() NVCC {
	f.nvccOnce.Do(func() {
		for i, cand := range []string{f.path("nvcc"), "/usr/local/cuda/bin/nvcc"} {
			if cand == "" || (i == 1 && cand == f.path("nvcc")) {
				continue
			}
			res, err := runx.Run(f.ctx, cand, "--version")
			if err != nil {
				continue
			}
			n := NVCC{Path: cand}
			if m := nvccRe.FindStringSubmatch(res.Stdout); m != nil {
				n.Version = m[1]
			}
			if strings.Contains(cand, "/") {
				n.Home = filepath.Dir(filepath.Dir(cand))
			} else {
				n.Home = "/usr/local/cuda"
			}
			f.nvcc = n
			return
		}
	})
	return f.nvcc
}
