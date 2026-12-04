// Package runx runs external tools (nvidia-smi, dcgmi, all_reduce_perf, ...).
// Every command must go through it, never os/exec directly, because it gives us:
//
//   - timeouts (app.Opts.Timeout) and -v tracing of what was run;
//   - record mode: GPUDX_RECORD=dir saves every command's output as a fixture;
//   - replay mode: GPUDX_FIXTURES=dir answers commands from those fixtures, so every
//     GPU command can be developed and demoed on a laptop with no GPU.
package runx

import (
	"bytes"
	"context"
	"crypto/sha1"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/jadechip/gpudx/internal/app"
)

// Result of one command.
type Result struct {
	Stdout   string
	Stderr   string
	ExitCode int
	Duration time.Duration
}

// WaitDelay is how long Run waits for a killed (timed-out) command's output to close.
const WaitDelay = 2 * time.Second

// ErrNotFound means the executable is not installed (or no fixture exists in replay mode).
var ErrNotFound = errors.New("not found")

// Run executes name with args under the global timeout. A non-zero exit returns the
// Result *and* an error, so callers can still parse output from tools that exit 1 on
// warnings.
func Run(ctx context.Context, name string, args ...string) (Result, error) {
	return RunEnv(ctx, nil, name, args...)
}

// RunEnv is Run with extra environment variables ("KEY=VALUE").
func RunEnv(ctx context.Context, env []string, name string, args ...string) (Result, error) {
	if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
		return replay(dir, name, args)
	}
	if _, err := exec.LookPath(name); err != nil {
		return Result{ExitCode: -1}, fmt.Errorf("%s: %w", name, ErrNotFound)
	}
	timeout := app.Opts.Timeout
	if timeout <= 0 {
		timeout = 30 * time.Second
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, name, args...)
	// A child that keeps stdout open (a grandchild, or a tool hung in the driver) must not
	// hold Run past its timeout: after the kill, stop waiting for its output.
	cmd.WaitDelay = WaitDelay
	if len(env) > 0 {
		cmd.Env = append(os.Environ(), env...)
	}
	var out, errb bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &errb
	start := time.Now()
	if app.Opts.Verbose {
		fmt.Fprintf(os.Stderr, "\033[2m$ %s %s\033[0m\n", strings.Join(env, " "), shellJoin(name, args))
	}
	err := cmd.Run()
	res := Result{Stdout: out.String(), Stderr: errb.String(), Duration: time.Since(start)}
	if cmd.ProcessState != nil {
		res.ExitCode = cmd.ProcessState.ExitCode()
	}
	if ctx.Err() == context.DeadlineExceeded {
		err = fmt.Errorf("%s timed out after %s", name, timeout)
	} else if err != nil {
		err = fmt.Errorf("%s: %w (exit %d): %s", name, err, res.ExitCode, firstLine(res.Stderr))
	}
	if dir := os.Getenv("GPUDX_RECORD"); dir != "" {
		c, _ := ctx.Value(captureKey{}).(*Capture)
		if !c.hold(name, args, res) {
			recordUnlessCommitted(dir, name, args, res, c != nil)
		}
	}
	return res, err
}

// A recording holds one refresh: the /proc reads of a job discovery and the outputs of
// the commands it ran (nvidia-smi), from the same moment. Discovery runs its commands
// with a Capture and commits it when it records its /proc reads; commands run outside
// a refresh (a health check) don't overwrite what a refresh committed.

// Capture holds the outputs of the commands run with its context until Commit.
type Capture struct {
	mu   sync.Mutex
	outs []capturedRun
	done bool
}

type capturedRun struct {
	name string
	args []string
	res  Result
}

type captureKey struct{}

// WithCapture makes Run hold, while recording, the outputs of commands run with ctx
// until c.Commit (nothing is held when not recording).
func WithCapture(ctx context.Context, c *Capture) context.Context {
	return context.WithValue(ctx, captureKey{}, c)
}

// hold keeps a command's output for Commit; false once committed (a late answer is
// recorded at once) or without a capture.
func (c *Capture) hold(name string, args []string, res Result) bool {
	if c == nil {
		return false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.done {
		return false
	}
	c.outs = append(c.outs, capturedRun{name, args, res})
	return true
}

// Commit records the held outputs, which later commands run outside a refresh then
// leave alone.
func (c *Capture) Commit() {
	dir := os.Getenv("GPUDX_RECORD")
	c.mu.Lock()
	outs := c.outs
	c.outs, c.done = nil, true
	c.mu.Unlock()
	if dir == "" || Replaying() {
		return
	}
	for _, o := range outs {
		recordUnlessCommitted(dir, o.name, o.args, o.res, true)
	}
}

var committed = struct {
	sync.Mutex
	names map[string]bool
}{names: map[string]bool{}}

// recordUnlessCommitted records a command's output: always for a refresh (and marks
// it), else only if no refresh recorded that command.
func recordUnlessCommitted(dir, name string, args []string, res Result, refresh bool) {
	f := FixtureName(name, args)
	committed.Lock()
	defer committed.Unlock()
	if !refresh && committed.names[f] {
		return
	}
	if refresh {
		committed.names[f] = true
	}
	record(dir, name, args, res)
}

// Has reports whether an executable is available (always true in replay mode if a
// fixture for it exists with any arguments).
func Has(name string) bool {
	if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
		m, _ := filepath.Glob(filepath.Join(dir, sanitize(name)+"*"))
		return len(m) > 0
	}
	_, err := exec.LookPath(name)
	return err == nil
}

// Replaying reports whether we are answering from fixtures (commands may want to skip
// live-only behaviour such as sending signals).
func Replaying() bool { return os.Getenv("GPUDX_FIXTURES") != "" }

// FixtureName is the file a command's output is recorded to / replayed from:
// "nvidia-smi -q -x" -> "nvidia-smi__-q_-x.txt".
func FixtureName(name string, args []string) string {
	s := sanitize(name)
	if len(args) > 0 {
		s += "__" + sanitize(strings.Join(args, "_"))
	}
	if len(s) > 180 { // keep names portable; a hash of the full command keeps them unique
		sum := sha1.Sum([]byte(s))
		s = s[:160] + "-" + hex.EncodeToString(sum[:])[:12]
	}
	return s + ".txt"
}

var unsafe = regexp.MustCompile(`[^A-Za-z0-9._=,+-]+`)

func sanitize(s string) string { return unsafe.ReplaceAllString(s, "-") }

func record(dir, name string, args []string, r Result) {
	_ = os.MkdirAll(dir, 0o755)
	_ = os.WriteFile(filepath.Join(dir, FixtureName(name, args)), []byte(r.Stdout), 0o644)
	if r.ExitCode != 0 || r.Stderr != "" {
		meta := fmt.Sprintf("exit=%d\n%s", r.ExitCode, r.Stderr)
		_ = os.WriteFile(filepath.Join(dir, FixtureName(name, args)+".meta"), []byte(meta), 0o644)
	}
}

// legacyFixtureName is the pre-hash scheme (plain truncation at 180 characters), still
// accepted on replay so older recordings keep working.
func legacyFixtureName(name string, args []string) string {
	s := sanitize(name)
	if len(args) > 0 {
		s += "__" + sanitize(strings.Join(args, "_"))
	}
	if len(s) > 180 {
		s = s[:180]
	}
	return s + ".txt"
}

func replay(dir, name string, args []string) (Result, error) {
	p := filepath.Join(dir, FixtureName(name, args))
	if _, err := os.Stat(p); err != nil {
		if lp := filepath.Join(dir, legacyFixtureName(name, args)); lp != p {
			if _, err := os.Stat(lp); err == nil {
				p = lp
			}
		}
	}
	b, err := os.ReadFile(p)
	if err != nil {
		return Result{ExitCode: -1}, fmt.Errorf("%s %s: no fixture %s: %w", name, strings.Join(args, " "), filepath.Base(p), ErrNotFound)
	}
	res := Result{Stdout: string(b)}
	if m, err := os.ReadFile(p + ".meta"); err == nil {
		var code int
		lines := strings.SplitN(string(m), "\n", 2)
		fmt.Sscanf(lines[0], "exit=%d", &code)
		res.ExitCode = code
		if len(lines) > 1 {
			res.Stderr = lines[1]
		}
		if code != 0 {
			return res, fmt.Errorf("%s: exit %d: %s", name, code, firstLine(res.Stderr))
		}
	}
	return res, nil
}

func firstLine(s string) string {
	s = strings.TrimSpace(s)
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return s[:i]
	}
	return s
}

func shellJoin(name string, args []string) string {
	parts := []string{name}
	for _, a := range args {
		if strings.ContainsAny(a, " \t\"'$") {
			a = "'" + strings.ReplaceAll(a, "'", `'\''`) + "'"
		}
		parts = append(parts, a)
	}
	return strings.Join(parts, " ")
}

// ReadFile reads a host file (e.g. /proc/..., /sys/...). In replay mode it reads
// "<fixtures>/files/<path with / replaced by _>" instead, so file-based checks can be
// demoed too. Record mode copies the file there.
func ReadFile(path string) ([]byte, error) {
	if dir := os.Getenv("GPUDX_FIXTURES"); dir != "" {
		return os.ReadFile(filepath.Join(dir, "files", sanitize(strings.TrimPrefix(path, "/"))))
	}
	b, err := os.ReadFile(path)
	if dir := os.Getenv("GPUDX_RECORD"); dir != "" && err == nil {
		_ = os.MkdirAll(filepath.Join(dir, "files"), 0o755)
		_ = os.WriteFile(filepath.Join(dir, "files", sanitize(strings.TrimPrefix(path, "/"))), b, 0o644)
	}
	return b, err
}
