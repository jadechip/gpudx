package doctor

import (
	"context"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/jadechip/gpudx/internal/runx"
)

// Worker is a running PyTorch distributed process and the debugging-related part of its
// environment.
type Worker struct {
	PID  int               `json:"pid"`
	Comm string            `json:"comm"`
	Cmd  string            `json:"cmd,omitempty"`
	Env  map[string]string `json:"env"`
}

// Rank returns the RANK (or LOCAL_RANK) variable, or -1.
func (w Worker) Rank() int {
	for _, k := range []string{"RANK", "LOCAL_RANK"} {
		if n, err := strconv.Atoi(w.Env[k]); err == nil {
			return n
		}
	}
	return -1
}

// envKeep says which environment variables gpudx reads from other processes. Everything
// else is dropped before it is looked at or recorded, so tokens and keys never end up in
// fixtures.
func envKeep(k string) bool {
	switch k {
	case "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "CUDA_VISIBLE_DEVICES", "VIRTUAL_ENV", "PYTHONFAULTHANDLER":
		return true
	}
	for _, p := range []string{"TORCH_NCCL_", "TORCH_FR_", "TORCH_DISTRIBUTED_", "NCCL_", "TORCHELASTIC_RUN_ID"} {
		if strings.HasPrefix(k, p) {
			return !strings.Contains(k, "TOKEN") && !strings.Contains(k, "KEY") && !strings.Contains(k, "SECRET")
		}
	}
	return false
}

// readFiltered reads a host file, passes it through keep (which drops anything sensitive),
// and records only the kept bytes. Replay reads files/<path> as runx.ReadFile does.
func readFiltered(path string, keep func([]byte) []byte) ([]byte, error) {
	if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
		return os.ReadFile(filepath.Join(dir, "files", fixtureFile(path, "")))
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	b = keep(b)
	if dir := os.Getenv("GPUDX_RECORD"); dir != "" {
		_ = os.MkdirAll(filepath.Join(dir, "files"), 0o755)
		_ = os.WriteFile(filepath.Join(dir, "files", fixtureFile(path, "")), b, 0o644)
	}
	return b, nil
}

func splitNUL(b []byte) []string {
	return strings.FieldsFunc(string(b), func(r rune) bool { return r == 0 || r == '\n' })
}

// readEnviron reads /proc/<pid>/environ keeping only envKeep variables.
func readEnviron(pid int) (map[string]string, error) {
	b, err := readFiltered("/proc/"+strconv.Itoa(pid)+"/environ", func(b []byte) []byte {
		var kept []string
		for _, kv := range splitNUL(b) {
			if k, _, ok := strings.Cut(kv, "="); ok && envKeep(k) {
				kept = append(kept, kv)
			}
		}
		sort.Strings(kept)
		return []byte(strings.Join(kept, "\x00"))
	})
	if err != nil {
		return nil, err
	}
	env := map[string]string{}
	for _, kv := range splitNUL(b) {
		if k, v, ok := strings.Cut(kv, "="); ok && envKeep(k) {
			env[k] = v
		}
	}
	return env, nil
}

// readCmdline returns a process's program and script (later arguments may hold secrets).
func readCmdline(pid int) string {
	b, err := readFiltered("/proc/"+strconv.Itoa(pid)+"/cmdline", func(b []byte) []byte {
		argv := strings.Split(strings.TrimRight(string(b), "\x00"), "\x00")
		if len(argv) > 3 {
			argv = argv[:3]
		}
		return []byte(strings.Join(argv, "\x00"))
	})
	if err != nil {
		return ""
	}
	return strings.Join(splitNUL(b), " ")
}

// pythonComm reports whether a process name looks like a Python / PyTorch process.
func pythonComm(c string) bool {
	return strings.HasPrefix(c, "python") || c == "pt_main_thread" || c == "torchrun" || strings.HasPrefix(c, "pt_")
}

// Workers finds running PyTorch distributed workers (processes with RANK / LOCAL_RANK in
// their environment). unreadable counts Python processes whose environment could not be
// read (another user's, without root).
func Workers(ctx context.Context) (ws []Worker, unreadable int, err error) {
	res, err := runx.Run(ctx, "ps", "-eo", "pid=,comm=")
	if err != nil && res.Stdout == "" {
		return nil, 0, err
	}
	for _, line := range strings.Split(res.Stdout, "\n") {
		f := strings.Fields(line)
		if len(f) < 2 {
			continue
		}
		pid, err := strconv.Atoi(f[0])
		if err != nil || !pythonComm(f[1]) {
			continue
		}
		env, err := readEnviron(pid)
		if err != nil {
			unreadable++
			continue
		}
		if env["RANK"] == "" && env["LOCAL_RANK"] == "" {
			continue
		}
		w := Worker{PID: pid, Comm: f[1], Env: env}
		w.Cmd = readCmdline(pid)
		ws = append(ws, w)
	}
	sort.Slice(ws, func(i, j int) bool { return ws[i].Rank() < ws[j].Rank() })
	return ws, unreadable, nil
}
