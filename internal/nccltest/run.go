package nccltest

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/runx"
)

// Ops are the collectives nccl-tests can benchmark, default first.
var Ops = []string{"all_reduce", "all_gather", "reduce_scatter", "alltoall", "broadcast", "reduce", "sendrecv"}

// Binary is the nccl-tests executable for an op: "all_reduce" -> "all_reduce_perf".
func Binary(op string) string { return strings.TrimSuffix(op, "_perf") + "_perf" }

// ValidOp reports whether op is one of Ops.
func ValidOp(op string) bool {
	op = strings.TrimSuffix(op, "_perf")
	for _, o := range Ops {
		if o == op {
			return true
		}
	}
	return false
}

// SearchDirs are checked after PATH for nccl-tests builds.
var SearchDirs = []string{
	"/opt/gpudx/nccl-tests/src/build",
	"/opt/nccl-tests/build",
	"/usr/local/nccl-tests/build",
	"/opt/gpu-lab/nccl-tests/src/build",
}

// Find returns how to invoke op's binary (a bare name on PATH or an absolute path), and
// false if it is not installed.
func Find(op string) (string, bool) {
	bin := Binary(op)
	if runx.Has(bin) {
		return bin, true
	}
	for _, d := range SearchDirs {
		p := d + "/" + bin
		if runx.Has(p) {
			return p, true
		}
	}
	return bin, false
}

// Installed lists which ops have a binary.
func Installed() map[string]string {
	m := map[string]string{}
	for _, op := range Ops {
		if p, ok := Find(op); ok {
			m[op] = p
		}
	}
	return m
}

// Options for one benchmark run.
type Options struct {
	Op      string        // all_reduce (default), all_gather, ...
	Min     string        // smallest message, e.g. "8M" (-b)
	Max     string        // largest message, e.g. "1G" (-e)
	Factor  int           // size multiplication factor between rows (-f); <= 0 means 2
	GPUs    int           // GPUs in the single process (-g)
	Iters   int           // timed iterations per size (-n); <= 0 keeps nccl-tests' default (20)
	Warmup  int           // warmup iterations per size (-w); <= 0 keeps nccl-tests' default
	Env     []string      // extra NCCL_* settings, e.g. NCCL_P2P_DISABLE=1
	Timeout time.Duration // <= 0 keeps the global --timeout
}

// DebugEnv makes NCCL log what it decided, so the transport is evidence from the same
// run: INIT has the "Channel .. via P2P/SHM/NET" lines and the P2P check, ENV the NCCL_*
// settings it read, GRAPH the path type its topology search found, P2P why P2P was or
// was not used.
var DebugEnv = []string{"NCCL_DEBUG=INFO", "NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH,P2P"}

// Command returns the command line Run executes (the extra env goes through `env` so the
// command is copy-pasteable and each variant records to its own fixture). -n and -w are
// only passed when set, so the default command line stays "-b MIN -e MAX -f 2 -g N".
func Command(o Options) (string, []string) {
	bin, _ := Find(o.Op)
	f := o.Factor
	if f <= 0 {
		f = 2
	}
	args := []string{"-b", o.Min, "-e", o.Max, "-f", strconv.Itoa(f), "-g", strconv.Itoa(o.GPUs)}
	if o.Iters > 0 {
		args = append(args, "-n", strconv.Itoa(o.Iters))
	}
	if o.Warmup > 0 {
		args = append(args, "-w", strconv.Itoa(o.Warmup))
	}
	if len(o.Env) == 0 {
		return bin, args
	}
	return "env", append(append(append([]string{}, o.Env...), bin), args...)
}

// Run runs one benchmark and parses it. A run that produced no result rows returns the
// parsed result (with Errors) and an error.
func Run(ctx context.Context, o Options) (*Result, error) {
	if o.Op == "" {
		o.Op = "all_reduce"
	}
	if _, ok := Find(o.Op); !ok {
		return nil, fmt.Errorf("%s is not installed (gpudx setup nccl-tests)", Binary(o.Op))
	}
	name, args := Command(o)
	var res runx.Result
	var err error
	withTimeout(o.Timeout, func() { res, err = runx.RunEnv(ctx, DebugEnv, name, args...) })
	r := Parse(res.Stdout + "\n" + res.Stderr)
	r.Op = strings.TrimSuffix(o.Op, "_perf")
	r.Env = o.Env
	r.Command = strings.TrimSpace(strings.Join(append([]string{name}, args...), " "))
	if r.GPUs == 0 {
		r.GPUs = o.GPUs
	}
	if len(r.Rows) == 0 {
		if len(r.Errors) > 0 {
			return r, fmt.Errorf("%s failed: %s", Binary(o.Op), r.Errors[0])
		}
		if err != nil {
			return r, err
		}
		return r, fmt.Errorf("%s printed no results", Binary(o.Op))
	}
	return r, nil
}

// GPUCount counts GPUs with `nvidia-smi -L`.
func GPUCount(ctx context.Context) (int, error) {
	res, err := runx.Run(ctx, "nvidia-smi", "-L")
	if err != nil {
		return 0, err
	}
	n := 0
	for _, l := range strings.Split(res.Stdout, "\n") {
		if strings.HasPrefix(strings.TrimSpace(l), "GPU ") {
			n++
		}
	}
	return n, nil
}

// withTimeout raises the global per-command timeout for fn (runx reads app.Opts.Timeout).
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

func runxRun(ctx context.Context, name string, args ...string) (string, error) {
	res, err := runx.Run(ctx, name, args...)
	return res.Stdout, err
}
