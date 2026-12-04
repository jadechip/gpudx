package job

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/jadechip/gpudx/internal/runx"
)

// Frame is one Python stack frame.
type Frame struct {
	File string `json:"file"`
	Line int    `json:"line"`
	Func string `json:"func"`
}

// Thread is one thread's stack, innermost frame first.
type Thread struct {
	ID      string  `json:"id"`
	Name    string  `json:"name,omitempty"`
	Current bool    `json:"current,omitempty"` // the thread that handled the signal (faulthandler)
	Idle    bool    `json:"idle,omitempty"`    // py-spy: not running Python code
	Frames  []Frame `json:"frames"`
}

// Stack is a rank's Python stacks, or why there are none.
type Stack struct {
	Rank    int      `json:"rank"`
	PID     int      `json:"pid"`
	Source  string   `json:"source,omitempty"` // "py-spy" | "faulthandler (SIGUSR1)"
	Threads []Thread `json:"threads,omitempty"`
	Summary string   `json:"summary,omitempty"` // where the main thread is, in one line
	Why     string   `json:"why,omitempty"`     // why there is no stack
	PySpy   string   `json:"py_spy,omitempty"`  // why py-spy was not used
	Cmd     string   `json:"cmd,omitempty"`     // what was run
	Signal  bool     `json:"sent_signal,omitempty"`
}

// StackOptions say how far gpudx may go to get a stack.
type StackOptions struct {
	Signal bool          // allow SIGUSR1 (only if a handler is installed)
	Wait   time.Duration // how long to wait for the dump in the log (default 3 s)
}

// GetStack gets a rank's Python stack: py-spy if installed and permitted; otherwise,
// with o.Signal, SIGUSR1 when the process handles it (faulthandler), reading the new
// dump from the rank's log. It never signals a process without a SIGUSR1 handler (that
// would kill it) or a stopped one (it can't run the handler until resumed).
func GetStack(ctx context.Context, r *Rank, o StackOptions) Stack {
	st := Stack{Rank: r.Rank, PID: r.PID}
	if o.Wait <= 0 {
		o.Wait = 3 * time.Second
	}
	var pyspyErr string
	if runx.Has("py-spy") {
		st.Cmd = fmt.Sprintf("py-spy dump --pid %d", r.PID)
		res, err := runx.Run(ctx, "py-spy", "dump", "--pid", strconv.Itoa(r.PID))
		if th := ParsePySpy(res.Stdout); err == nil && len(th) > 0 {
			st.Source, st.Threads = "py-spy", th
			st.Summary = Summarize(th)
			return st
		}
		pyspyErr = "py-spy failed"
		if err != nil {
			pyspyErr += ": " + firstLine(strings.TrimSpace(res.Stderr+" "+err.Error()))
		}
	}
	st.PySpy = "not installed (gpudx setup installs it)"
	if pyspyErr != "" {
		st.PySpy = pyspyErr
	}
	why := func(s string) Stack {
		st.Why = s
		return st
	}
	switch {
	case !o.Signal && (r.State == "T" || r.State == "t"):
		return why("stopped: it can't run its SIGUSR1 handler until it gets SIGCONT")
	case !o.Signal:
		if r.SigUSR1 {
			return why(fmt.Sprintf("it handles SIGUSR1 (faulthandler?): --stack sends it and reads the dump from its log (kill -USR1 %d)", r.PID))
		}
		return why("it has no SIGUSR1 handler, so there is no safe way to dump it without py-spy")
	case r.State == "T" || r.State == "t":
		return why("stopped: it can't run its SIGUSR1 handler until it gets SIGCONT")
	case r.State == "Z":
		return why("it has exited (zombie)")
	case !r.SigUSR1 || r.SigUSR1Ign:
		return why("it has no SIGUSR1 handler: SIGUSR1 would kill it, so gpudx won't send it")
	case r.Log == nil || r.Log.Path == "":
		return why("its output does not go to a log file gpudx can read, so a faulthandler dump could not be collected")
	}
	st.Cmd = fmt.Sprintf("kill -USR1 %d", r.PID)
	text, err := signalAndRead(ctx, r, o.Wait)
	if err != nil {
		return why(err.Error())
	}
	st.Signal = true
	st.Threads = ParseFaulthandler(text)
	if len(st.Threads) == 0 {
		return why("sent SIGUSR1 but no stack dump appeared in " + r.Log.Path + " within " + o.Wait.String())
	}
	st.Source = "faulthandler (SIGUSR1)"
	st.Summary = Summarize(st.Threads)
	return st
}

// signalAndRead sends SIGUSR1 and returns what the rank appended to its log. Replay
// returns the recorded text (files/gpudx-stack-<pid>) without signalling anything.
func signalAndRead(ctx context.Context, r *Rank, wait time.Duration) (string, error) {
	key := "/gpudx-stack-" + strconv.Itoa(r.PID)
	if runx.Replaying() {
		b, err := runx.ProcRead(key)
		if err != nil {
			return "", fmt.Errorf("replay: no recorded stack dump for PID %d", r.PID)
		}
		return string(b), nil
	}
	path := r.Log.Path
	st, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	off := st.Size()
	if err := syscall.Kill(r.PID, syscall.SIGUSR1); err != nil {
		return "", fmt.Errorf("kill -USR1 %d: %v", r.PID, err)
	}
	deadline := time.Now().Add(wait)
	var text string
	lastLen, stableSince := -1, time.Time{}
	for time.Now().Before(deadline) {
		runx.ProcSleep(ctx, 150*time.Millisecond)
		text = readFrom(path, off)
		if strings.Contains(text, "most recent call first") {
			if len(text) == lastLen {
				if !stableSince.IsZero() && time.Since(stableSince) > 300*time.Millisecond {
					break
				}
			} else {
				lastLen, stableSince = len(text), time.Now()
			}
		}
	}
	runx.ProcRecord(key, []byte(text))
	return text, nil
}

func readFrom(path string, off int64) string {
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()
	if _, err := f.Seek(off, io.SeekStart); err != nil {
		return ""
	}
	b, _ := io.ReadAll(io.LimitReader(f, 1<<20))
	return string(b)
}

var (
	reFHHead   = regexp.MustCompile(`^(Current thread|Thread) (0x[0-9a-fA-F]+)(?: \[([^\]]*)\])? \(most recent call first\):`)
	reFHFrame  = regexp.MustCompile(`^\s+File "([^"]+)", line (\d+) in (\S+)`)
	reSpyHead  = regexp.MustCompile(`^Thread (\S+) \((active|idle|[^)]*)\)(?:: "([^"]*)")?`)
	reSpyFrame = regexp.MustCompile(`^\s+(\S+) \(([^():]+):(\d+)\)`)
)

// ParseFaulthandler parses Python faulthandler output (as written by SIGUSR1 with
// all_threads=True), ignoring interleaved log lines from other processes.
func ParseFaulthandler(text string) []Thread {
	var out []Thread
	var cur *Thread
	for _, l := range strings.Split(text, "\n") {
		if m := reFHHead.FindStringSubmatch(l); m != nil {
			out = append(out, Thread{ID: m[2], Name: m[3], Current: m[1] == "Current thread"})
			cur = &out[len(out)-1]
			continue
		}
		if cur != nil {
			if m := reFHFrame.FindStringSubmatch(l); m != nil {
				n, _ := strconv.Atoi(m[2])
				cur.Frames = append(cur.Frames, Frame{File: m[1], Line: n, Func: m[3]})
				continue
			}
			if strings.TrimSpace(l) == "" || strings.Contains(l, "<no Python frame>") {
				continue
			}
			cur = nil
		}
	}
	return out
}

// ParsePySpy parses `py-spy dump` output.
func ParsePySpy(text string) []Thread {
	var out []Thread
	var cur *Thread
	for _, l := range strings.Split(text, "\n") {
		if m := reSpyHead.FindStringSubmatch(l); m != nil {
			out = append(out, Thread{ID: m[1], Name: m[3], Idle: m[2] == "idle"})
			cur = &out[len(out)-1]
			continue
		}
		if cur != nil {
			if m := reSpyFrame.FindStringSubmatch(l); m != nil {
				n, _ := strconv.Atoi(m[3])
				cur.Frames = append(cur.Frames, Frame{File: m[2], Line: n, Func: m[1]})
			}
		}
	}
	return out
}

func isLib(file string) bool {
	return strings.Contains(file, "site-packages") || strings.Contains(file, "dist-packages") || strings.Contains(file, "/lib/python3") || strings.HasPrefix(file, "<")
}

// MainThread picks the thread that runs the training loop: py-spy's MainThread, else
// the thread whose outermost frame is a user module (<module>), else the current one.
func MainThread(ts []Thread) *Thread {
	for i := range ts {
		if ts[i].Name == "MainThread" {
			return &ts[i]
		}
	}
	for i := range ts {
		if n := len(ts[i].Frames); n > 0 && ts[i].Frames[n-1].Func == "<module>" {
			return &ts[i]
		}
	}
	for i := range ts {
		if ts[i].Current {
			return &ts[i]
		}
	}
	if len(ts) > 0 {
		return &ts[0]
	}
	return nil
}

// Summarize says where the main thread is: its innermost frame and, if that is library
// code, the first frame of the user's own code that led there.
func Summarize(ts []Thread) string {
	t := MainThread(ts)
	if t == nil || len(t.Frames) == 0 {
		return ""
	}
	top := t.Frames[0]
	s := fmt.Sprintf("%s (%s:%d)", top.Func, filepath.Base(top.File), top.Line)
	if isLib(top.File) {
		for _, f := range t.Frames[1:] {
			if !isLib(f.File) {
				s += fmt.Sprintf(" ← %s (%s:%d)", f.Func, filepath.Base(f.File), f.Line)
				break
			}
		}
	}
	return s
}
