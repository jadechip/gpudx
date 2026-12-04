package gpucmd

import (
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/jadechip/gpudx/internal/runx"
)

// Container detection and /proc scanning. Live, files are read directly rather than via
// runx.ReadFile: in record mode runx copies every file it reads into the fixture
// directory, and /proc/<pid>/environ and cmdline of arbitrary processes can hold
// secrets (tokens, keys). We record only the processes we report on, with the
// environment reduced to the variables gpudx uses. In replay mode everything comes from
// <fixtures>/files/ through runx.ReadFile as usual.

// containerInfo says whether we run inside a container and why we think so.
type containerInfo struct {
	InContainer bool   `json:"in_container"`
	Evidence    string `json:"evidence,omitempty"`
}

func detectContainer() containerInfo {
	if _, err := runx.ReadFile("/.dockerenv"); err == nil {
		return containerInfo{true, "/.dockerenv exists"}
	}
	if _, err := runx.ReadFile("/run/.containerenv"); err == nil {
		return containerInfo{true, "/run/.containerenv exists (podman)"}
	}
	if b, err := runx.ReadFile("/proc/1/cgroup"); err == nil {
		s := string(b)
		for _, k := range []string{"kubepods", "docker", "containerd", "libpod", "lxc"} {
			if strings.Contains(s, k) {
				return containerInfo{true, "PID 1's cgroup mentions " + k}
			}
		}
		if strings.TrimSpace(s) == "0::/" {
			return containerInfo{true, "PID 1 sits at the root of a private cgroup namespace"}
		}
	}
	return containerInfo{}
}

// pidVisible reports whether a PID exists in our PID namespace.
func pidVisible(pid int) bool {
	_, err := readProc(pid, "cmdline")
	return err == nil
}

// readProc reads /proc/<pid>/<name> (see the note at the top of this file).
func readProc(pid int, name string) ([]byte, error) {
	p := "/proc/" + strconv.Itoa(pid) + "/" + name
	if runx.Replaying() {
		return runx.ReadFile(p)
	}
	return os.ReadFile(p)
}

var fixtureSafe = regexp.MustCompile(`[^A-Za-z0-9._=,+-]+`)

// recordProc saves a (redacted) copy of a process's files in record mode, using the
// same naming as runx.ReadFile so replay finds them.
func recordProc(p *procInfo) {
	dir := os.Getenv("GPUDX_RECORD")
	if dir == "" || runx.Replaying() || p == nil {
		return
	}
	_ = os.MkdirAll(filepath.Join(dir, "files"), 0o755)
	save := func(name string, b []byte) {
		f := fixtureSafe.ReplaceAllString("proc/"+strconv.Itoa(p.PID)+"/"+name, "-")
		_ = os.WriteFile(filepath.Join(dir, "files", f), b, 0o644)
	}
	if b, err := readProc(p.PID, "cmdline"); err == nil {
		save("cmdline", b)
	}
	if b, err := readProc(p.PID, "status"); err == nil {
		save("status", b)
	}
	var env []string
	for _, k := range sortedKeys(p.Env) {
		env = append(env, k+"="+p.Env[k])
	}
	save("environ", []byte(strings.Join(env, "\x00")+"\x00"))
}

// listPIDs lists processes: /proc live, or the PIDs present in the fixture files.
func listPIDs() []int {
	var pids []int
	if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
		m, _ := filepath.Glob(filepath.Join(dir, "files", "proc-*-cmdline"))
		for _, f := range m {
			s := strings.TrimSuffix(strings.TrimPrefix(filepath.Base(f), "proc-"), "-cmdline")
			if pid, err := strconv.Atoi(s); err == nil {
				pids = append(pids, pid)
			}
		}
	} else {
		ents, _ := os.ReadDir("/proc")
		for _, e := range ents {
			if pid, err := strconv.Atoi(e.Name()); err == nil {
				pids = append(pids, pid)
			}
		}
	}
	sort.Ints(pids)
	return pids
}

// envKeys are the variables gpudx looks at (everything else is dropped on read).
var envKeys = map[string]bool{
	"RANK": true, "LOCAL_RANK": true, "WORLD_SIZE": true, "LOCAL_WORLD_SIZE": true, "GROUP_RANK": true,
	"CUDA_VISIBLE_DEVICES": true, "NVIDIA_VISIBLE_DEVICES": true, "TORCHELASTIC_RUN_ID": true,
	"MASTER_ADDR": true, "MASTER_PORT": true, "SLURM_PROCID": true, "SLURM_LOCALID": true,
	"OMPI_COMM_WORLD_RANK": true, "OMPI_COMM_WORLD_LOCAL_RANK": true, "PMI_RANK": true,
}

// procInfo is what we learn about one local process.
type procInfo struct {
	PID         int               `json:"pid"`
	PPID        int               `json:"ppid"`
	NSpid       []int             `json:"nspid,omitempty"` // this PID in each nested namespace, outermost first
	Cmdline     []string          `json:"cmdline"`
	Env         map[string]string `json:"env,omitempty"`
	EnvReadable bool              `json:"-"`
}

func (p *procInfo) command() string { return strings.Join(p.Cmdline, " ") }

// readProcInfo reads cmdline, status and the interesting part of environ.
func readProcInfo(pid int) (*procInfo, error) {
	cl, err := readProc(pid, "cmdline")
	if err != nil {
		return nil, err
	}
	p := &procInfo{PID: pid, Env: map[string]string{}}
	for _, a := range strings.Split(strings.TrimRight(string(cl), "\x00"), "\x00") {
		if a != "" {
			p.Cmdline = append(p.Cmdline, a)
		}
	}
	if st, err := readProc(pid, "status"); err == nil {
		for _, l := range strings.Split(string(st), "\n") {
			k, v, ok := strings.Cut(l, ":")
			if !ok {
				continue
			}
			switch k {
			case "PPid":
				p.PPID, _ = strconv.Atoi(strings.TrimSpace(v))
			case "NSpid":
				for _, f := range strings.Fields(v) {
					if n, err := strconv.Atoi(f); err == nil {
						p.NSpid = append(p.NSpid, n)
					}
				}
			}
		}
	}
	if env, err := readProc(pid, "environ"); err == nil {
		p.EnvReadable = true
		for _, kv := range strings.Split(string(env), "\x00") {
			if k, v, ok := strings.Cut(kv, "="); ok && envKeys[k] {
				p.Env[k] = v
			}
		}
	}
	return p, nil
}

// rankOf returns the process's global rank from torchrun's RANK (or MPI/SLURM
// equivalents when allowFallback), and whether it has one.
func (p *procInfo) rankOf(allowFallback bool) (int, bool) {
	keys := []string{"RANK"}
	if allowFallback {
		keys = append(keys, "OMPI_COMM_WORLD_RANK", "PMI_RANK", "SLURM_PROCID")
	}
	for _, k := range keys {
		if v, ok := p.Env[k]; ok {
			if n, err := strconv.Atoi(v); err == nil {
				return n, true
			}
		}
	}
	return -1, false
}

func (p *procInfo) localRank() int {
	for _, k := range []string{"LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID"} {
		if v, ok := p.Env[k]; ok {
			if n, err := strconv.Atoi(v); err == nil {
				return n
			}
		}
	}
	return -1
}

func (p *procInfo) envInt(k string) int {
	if n, err := strconv.Atoi(p.Env[k]); err == nil {
		return n
	}
	return -1
}

func sortedKeys(m map[string]string) []string {
	ks := make([]string, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	return ks
}

// shortCommand makes a command line readable: "python3 -u train.py --config x.yaml"
// with the interpreter path trimmed.
func shortCommand(args []string) string {
	if len(args) == 0 {
		return ""
	}
	out := append([]string{filepath.Base(args[0])}, args[1:]...)
	return strings.Join(out, " ")
}
