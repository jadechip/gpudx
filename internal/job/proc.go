package job

import (
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/jadechip/gpudx/internal/runx"
)

// procReader reads /proc through runx (so replay works) and remembers what it read, in
// scrubbed form, so that record mode can save exactly the files of the job's processes
// and nothing else. Privacy by design: environ is reduced to allowlisted keys and
// cmdline secrets are redacted *before* anything is cached, displayed or recorded.
type procReader struct {
	mu    sync.Mutex
	files map[string][]byte // by runx.ReadKey: path, path@2, … for a file read several times
	reads map[string]int    // how often each path was read
	links map[string]string
	dirs  map[string][]string
}

func newProcReader() *procReader {
	return &procReader{files: map[string][]byte{}, reads: map[string]int{}, links: map[string]string{}, dirs: map[string][]string{}}
}

func pidPath(pid int, name string) string { return "/proc/" + strconv.Itoa(pid) + "/" + name }

// read reads a file and caches it for recording. Every read of the same path is kept
// (path, path@2, …), so that replay gives them back in order: a process's state before
// and after a CPU sample may differ, and the first one is what the screen showed.
func (r *procReader) read(path string) ([]byte, error) {
	r.mu.Lock()
	r.reads[path]++
	n := r.reads[path]
	r.mu.Unlock()
	b, err := runx.ProcReadNth(path, n)
	if err == nil {
		r.mu.Lock()
		r.files[runx.ReadKey(path, n)] = b
		r.mu.Unlock()
	}
	return b, err
}

// keep caches scrubbed content for path without reading it.
func (r *procReader) keep(path string, b []byte) {
	r.mu.Lock()
	r.files[path] = b
	r.mu.Unlock()
}

func (r *procReader) readlink(path string) (string, error) {
	t, err := runx.ProcReadlink(path)
	if err == nil {
		r.mu.Lock()
		r.links[path] = t
		r.mu.Unlock()
	}
	return t, err
}

func (r *procReader) readdir(path string) ([]string, error) {
	names, err := runx.ProcReadDir(path)
	if err == nil {
		r.mu.Lock()
		r.dirs[path] = names
		r.mu.Unlock()
	}
	return names, err
}

// cmdline reads and redacts a process's command line.
func (r *procReader) cmdline(pid int) ([]string, error) {
	path := pidPath(pid, "cmdline")
	b, err := runx.ProcRead(path)
	if err != nil {
		return nil, err
	}
	var args []string
	for _, a := range strings.Split(strings.TrimRight(string(b), "\x00"), "\x00") {
		if a != "" {
			args = append(args, a)
		}
	}
	args = RedactArgs(args)
	r.keep(path, []byte(strings.Join(args, "\x00")+"\x00"))
	return args, nil
}

// environ reads a process's environment and keeps only allowlisted keys.
func (r *procReader) environ(pid int) (map[string]string, error) {
	path := pidPath(pid, "environ")
	b, err := runx.ProcRead(path)
	if err != nil {
		return nil, err
	}
	env := FilterEnv(string(b))
	keys := make([]string, 0, len(env))
	for k := range env {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var sb strings.Builder
	for _, k := range keys {
		sb.WriteString(k + "=" + env[k] + "\x00")
	}
	r.keep(path, []byte(sb.String()))
	return env, nil
}

// flush records everything read about the kept PIDs (plus filtered global files).
// listenInodes limits /proc/net/tcp* to the job's own listening sockets.
func (r *procReader) flush(pids map[int]bool, listenInodes map[string]bool, extra map[string]bool) {
	if runx.Replaying() {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	owned := func(path string) bool {
		if extra[path] {
			return true
		}
		rest, ok := strings.CutPrefix(path, "/proc/")
		if !ok {
			return false
		}
		pidS, _, _ := strings.Cut(rest, "/")
		pid, err := strconv.Atoi(pidS)
		return err == nil && pids[pid]
	}
	for key, b := range r.files {
		p, n := key, 1
		if i := strings.LastIndexByte(key, '@'); i >= 0 {
			if k, err := strconv.Atoi(key[i+1:]); err == nil {
				p, n = key[:i], k
			}
		}
		switch {
		case p == "/proc/net/tcp" || p == "/proc/net/tcp6":
			runx.ProcRecordRead(p, n, filterTCP(b, listenInodes))
		case p == "/proc/uptime" || owned(p):
			runx.ProcRecordRead(p, n, b)
		default:
			continue
		}
		if n == r.reads[p] { // the last read: drop later reads an earlier refresh recorded
			runx.ProcForgetReadsAfter(p, n)
		}
	}
	for p, t := range r.links {
		if owned(p) {
			runx.ProcRecordLink(p, t)
		}
	}
	for p, names := range r.dirs {
		switch {
		case p == "/proc":
			var keep []string
			for _, n := range names {
				if pid, err := strconv.Atoi(n); err == nil && pids[pid] {
					keep = append(keep, n)
				}
			}
			runx.ProcRecordDir(p, keep)
		case owned(p):
			runx.ProcRecordDir(p, names)
		}
	}
}

// filterTCP keeps the header and the LISTEN rows whose inode is in keep.
func filterTCP(b []byte, keep map[string]bool) []byte {
	lines := strings.Split(string(b), "\n")
	out := []string{}
	for i, l := range lines {
		if i == 0 {
			out = append(out, l)
			continue
		}
		f := strings.Fields(l)
		if len(f) > 9 && keep[f[9]] {
			out = append(out, l)
		}
	}
	return []byte(strings.Join(out, "\n") + "\n")
}

// --- privacy ---

// envPrefixes and envKeys are the environment variables gpudx may read and record.
var envPrefixes = []string{"TORCHELASTIC_", "NCCL_", "TORCH_NCCL_", "TORCH_DISTRIBUTED_", "TORCH_FR_"}

var envKeys = map[string]bool{
	"RANK": true, "LOCAL_RANK": true, "WORLD_SIZE": true, "LOCAL_WORLD_SIZE": true, "GROUP_RANK": true,
	"GROUP_WORLD_SIZE": true, "ROLE_RANK": true, "ROLE_NAME": true, "ROLE_WORLD_SIZE": true,
	"MASTER_ADDR": true, "MASTER_PORT": true, "CUDA_VISIBLE_DEVICES": true, "NVIDIA_VISIBLE_DEVICES": true,
	"PYTHONUNBUFFERED": true, "OMP_NUM_THREADS": true, "TORCH_DISABLE_SHARE_RDZV_TCP_STORE": true,
	"SLURM_PROCID": true, "SLURM_LOCALID": true, "SLURM_NTASKS": true, "SLURM_JOB_ID": true,
	"OMPI_COMM_WORLD_RANK": true, "OMPI_COMM_WORLD_LOCAL_RANK": true, "OMPI_COMM_WORLD_SIZE": true,
	"PMI_RANK": true, "PMI_SIZE": true,
	"KUBERNETES_SERVICE_HOST": true, // set in every Kubernetes pod: restarts are the controller's
}

var secretName = regexp.MustCompile(`(?i)token|secret|passw|key|credential|auth`)

// AllowedEnv reports whether gpudx may read (and record) an environment variable.
func AllowedEnv(k string) bool {
	if secretName.MatchString(k) && !envKeys[k] {
		return false
	}
	if envKeys[k] {
		return true
	}
	for _, p := range envPrefixes {
		if strings.HasPrefix(k, p) {
			return true
		}
	}
	return false
}

// FilterEnv parses a NUL-separated environ and keeps only allowlisted keys.
func FilterEnv(environ string) map[string]string {
	env := map[string]string{}
	for _, kv := range strings.Split(environ, "\x00") {
		if k, v, ok := strings.Cut(kv, "="); ok && AllowedEnv(k) {
			env[k] = v
		}
	}
	return env
}

var secretFlag = regexp.MustCompile(`(?i)^(-{1,2}[\w.-]*(?:token|secret|passw|key|credential|auth)[\w.-]*)(=.*)?$`)

// RedactArgs replaces the values of command-line flags named like secrets
// (--NotebookApp.token=abc, --gui-apikey abc, --password=…) with "***".
func RedactArgs(args []string) []string {
	out := make([]string, len(args))
	copy(out, args)
	for i := 0; i < len(out); i++ {
		m := secretFlag.FindStringSubmatch(out[i])
		if m == nil {
			continue
		}
		if m[2] != "" {
			out[i] = m[1] + "=***"
		} else if i+1 < len(out) && !strings.HasPrefix(out[i+1], "-") {
			out[i+1] = "***"
			i++
		}
	}
	return out
}

// --- /proc parsing ---

// procStat is the part of /proc/<pid>/stat gpudx uses.
type procStat struct {
	Comm      string
	State     string
	PPID      int
	PGID      int
	Ticks     uint64 // utime + stime, in clock ticks
	Threads   int
	StartTick uint64 // since boot
	RSSPages  int64
}

// parseStat parses /proc/<pid>/stat; comm may contain spaces and parentheses.
func parseStat(b []byte) (procStat, bool) {
	s := string(b)
	i, j := strings.IndexByte(s, '('), strings.LastIndexByte(s, ')')
	if i < 0 || j < i {
		return procStat{}, false
	}
	st := procStat{Comm: s[i+1 : j]}
	f := strings.Fields(s[j+1:])
	if len(f) < 22 {
		return st, false
	}
	// f[0] = state (field 3), f[1] = ppid (4), f[2] = pgrp (5), f[11] = utime (14),
	// f[12] = stime (15), f[17] = num_threads (20), f[19] = starttime (22), f[21] = rss (24)
	st.State = f[0]
	st.PPID, _ = strconv.Atoi(f[1])
	st.PGID, _ = strconv.Atoi(f[2])
	ut, _ := strconv.ParseUint(f[11], 10, 64)
	stt, _ := strconv.ParseUint(f[12], 10, 64)
	st.Ticks = ut + stt
	st.Threads, _ = strconv.Atoi(f[17])
	st.StartTick, _ = strconv.ParseUint(f[19], 10, 64)
	st.RSSPages, _ = strconv.ParseInt(f[21], 10, 64)
	return st, true
}

// procStatus is the part of /proc/<pid>/status gpudx uses.
type procStatus struct {
	SigCgt, SigIgn, SigBlk uint64
	NSpid                  []int
	VmRSSKiB               int64
	Threads                int
}

func parseStatus(b []byte) procStatus {
	var st procStatus
	for _, l := range strings.Split(string(b), "\n") {
		k, v, ok := strings.Cut(l, ":")
		if !ok {
			continue
		}
		v = strings.TrimSpace(v)
		switch k {
		case "SigCgt":
			st.SigCgt, _ = strconv.ParseUint(v, 16, 64)
		case "SigIgn":
			st.SigIgn, _ = strconv.ParseUint(v, 16, 64)
		case "SigBlk":
			st.SigBlk, _ = strconv.ParseUint(v, 16, 64)
		case "NSpid":
			for _, f := range strings.Fields(v) {
				if n, err := strconv.Atoi(f); err == nil {
					st.NSpid = append(st.NSpid, n)
				}
			}
		case "VmRSS":
			st.VmRSSKiB, _ = strconv.ParseInt(strings.Fields(v + " 0")[0], 10, 64)
		case "Threads":
			st.Threads, _ = strconv.Atoi(v)
		}
	}
	return st
}

// sigBit is the mask bit of a signal number in SigCgt/SigIgn/SigBlk.
func sigBit(sig int) uint64 { return 1 << uint(sig-1) }

const (
	sigUSR1 = 10
	sigCONT = 18
)

// tcpListen is one LISTEN row of /proc/net/tcp{,6}.
type tcpListen struct {
	Addr  string
	Port  int
	Inode string
}

// parseTCP returns the LISTEN rows of /proc/net/tcp or tcp6.
func parseTCP(b []byte) []tcpListen {
	var out []tcpListen
	for i, l := range strings.Split(string(b), "\n") {
		f := strings.Fields(l)
		if i == 0 || len(f) < 10 || f[3] != "0A" {
			continue
		}
		hostHex, portHex, ok := strings.Cut(f[1], ":")
		if !ok {
			continue
		}
		port, err := strconv.ParseUint(portHex, 16, 32)
		if err != nil {
			continue
		}
		out = append(out, tcpListen{Addr: hexAddr(hostHex), Port: int(port), Inode: f[9]})
	}
	return out
}

// hexAddr decodes /proc/net/tcp's little-endian hex addresses.
func hexAddr(h string) string {
	switch len(h) {
	case 8:
		var b [4]byte
		for i := 0; i < 4; i++ {
			v, _ := strconv.ParseUint(h[i*2:i*2+2], 16, 8)
			b[3-i] = byte(v)
		}
		return strconv.Itoa(int(b[0])) + "." + strconv.Itoa(int(b[1])) + "." + strconv.Itoa(int(b[2])) + "." + strconv.Itoa(int(b[3]))
	case 32:
		if strings.Trim(h, "0") == "" {
			return "::"
		}
		if h == "00000000000000000000000001000000" {
			return "::1"
		}
		if strings.HasPrefix(h, "0000000000000000FFFF0000") {
			return hexAddr(h[24:])
		}
		return "[" + strings.ToLower(h) + "]"
	}
	return h
}

// --- plain words ---

// DriverMeaning is a rank's state meaning when it is in D state inside the NVIDIA driver.
const DriverMeaning = "blocked in the kernel, inside the NVIDIA driver (for seconds while CUDA initialises a GPU; for longer, the GPU or driver is stuck)"

// StateMeaning explains a /proc state letter.
func StateMeaning(s string) string {
	switch s {
	case "R":
		return "running (on a CPU or ready to run)"
	case "S":
		return "sleeping: waiting for something (normal for a blocked or idle thread)"
	case "D":
		return "blocked in the kernel, usually on storage or network I/O (can't be interrupted until it returns)"
	case "T":
		return "stopped by a signal (SIGSTOP/SIGTSTP): frozen until it gets SIGCONT"
	case "t":
		return "stopped by a debugger (ptrace)"
	case "Z":
		return "zombie: exited, but its parent has not collected it"
	case "X":
		return "dead"
	case "I":
		return "idle kernel thread"
	}
	return "unknown"
}

var reSymSuffix = regexp.MustCompile(`\.(constprop|isra|part|cold|llvm)(\.\d+)*$`)

// InDriver reports whether a kernel wait channel is inside the NVIDIA driver
// (os_acquire_rwlock_read, os_acquire_mutex, uvm_gpu_retain_by_uuid, nv_*, _nv*, rm_*):
// CUDA initialising a GPU waits there for seconds; a process that stays there means the
// GPU or the driver is stuck.
func InDriver(w string) bool {
	w = reSymSuffix.ReplaceAllString(w, "")
	for _, p := range []string{"os_", "nv", "_nv", "uvm", "rm_"} {
		if strings.HasPrefix(w, p) {
			return true
		}
	}
	return false
}

// WchanMeaning translates a kernel wait channel into plain words.
func WchanMeaning(w, state string) string {
	for {
		t := reSymSuffix.ReplaceAllString(w, "")
		if t == w {
			break
		}
		w = t
	}
	switch {
	case w == "" || w == "0":
		if state == "R" {
			return "on a CPU"
		}
		return ""
	case w == "do_signal_stop":
		return "stopped by a signal"
	case strings.HasPrefix(w, "ptrace_stop"):
		return "stopped by a debugger"
	case w == "hrtimer_nanosleep" || w == "do_nanosleep" || w == "clock_nanosleep" || strings.Contains(w, "nanosleep"):
		return "sleeping, e.g. time.sleep"
	case strings.HasPrefix(w, "futex"):
		return "waiting on a lock or condition variable"
	case w == "ep_poll" || strings.HasPrefix(w, "do_epoll"):
		return "waiting in an event loop (epoll)"
	case w == "do_select" || w == "core_sys_select":
		return "waiting in select()"
	case w == "do_sys_poll" || w == "do_poll":
		return "waiting in poll()"
	case strings.HasPrefix(w, "pipe_read") || w == "pipe_wait" || w == "pipe_wait_readable":
		return "reading a pipe"
	case strings.HasPrefix(w, "pipe_write") || w == "pipe_wait_writable":
		return "writing a pipe: the reader is not keeping up"
	case strings.HasPrefix(w, "unix_stream") || w == "unix_wait_for_peer":
		return "waiting on a UNIX socket"
	case w == "sk_wait_data" || w == "inet_csk_accept" || w == "wait_woken" || strings.HasPrefix(w, "tcp_"):
		return "waiting on a network socket"
	case w == "do_wait" || w == "kernel_wait4":
		return "waiting for a child process"
	case w == "schedule_hrtimeout_range" || w == "schedule_hrtimeout_range_clock" || w == "schedule_timeout":
		return "sleeping with a timeout"
	case strings.Contains(w, "io_schedule") || strings.Contains(w, "folio_wait") || strings.Contains(w, "wait_on_page") ||
		strings.Contains(w, "nfs") || strings.HasPrefix(w, "rpc_") || strings.Contains(w, "blk_") || strings.Contains(w, "jbd2") ||
		strings.Contains(w, "lock_page") || strings.Contains(w, "fuse"):
		return "waiting on disk or network storage I/O"
	case InDriver(w):
		return "inside the NVIDIA driver"
	case w == "__x64_sys_pause" || w == "sys_pause":
		return "paused"
	}
	return ""
}
