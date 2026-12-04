package comm

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/nccltest"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

// BenchOptions configure the benchmark. Zero fields take the quick defaults
// (all_reduce, -b 8M -e 512M -f 4 -n 10 -w 2, all GPUs), which finish in seconds.
type BenchOptions struct {
	nccltest.Options
	Force bool // run even when other processes use the GPUs
}

// Quick defaults: four sizes up to 512 MiB, enough to reach peak bus bandwidth on PCIe
// and NVLink while keeping `gpudx comm` well under a minute even over TCP sockets.
const (
	DefaultMin    = "8M"
	DefaultMax    = "512M"
	DefaultFactor = 4
	DefaultIters  = 10
	DefaultWarmup = 2
)

func (o *BenchOptions) fill() {
	if o.Op == "" {
		o.Op = "all_reduce"
	}
	if o.Min == "" {
		o.Min = DefaultMin
	}
	if o.Max == "" {
		o.Max = DefaultMax
	}
	if o.Factor == 0 {
		o.Factor = DefaultFactor
	}
	if o.Iters == 0 {
		o.Iters = DefaultIters
	}
	if o.Warmup == 0 {
		o.Warmup = DefaultWarmup
	}
	if o.Timeout <= 0 {
		o.Timeout = 5 * time.Minute
	}
}

// BenchRun is one benchmark: what ran, what it measured, and the reference link.
type BenchRun struct {
	Options   nccltest.Options     `json:"options"`
	Command   string               `json:"command,omitempty"`
	Result    *nccltest.Result     `json:"result,omitempty"`
	Error     string               `json:"error,omitempty"`
	Reference nccltest.Expectation `json:"reference"`
	NVLinkAll bool                 `json:"nvlink_all"` // every pair of the GPUs used is NV#
	Skipped   string               `json:"skipped,omitempty"`
	Busy      []int                `json:"busy_gpus,omitempty"`
	Load      []PCIeLoad           `json:"pcie_under_load,omitempty"`
}

// Ran reports whether the benchmark produced results.
func (b *BenchRun) Ran() bool { return b != nil && b.Result != nil && len(b.Result.Rows) > 0 }

// ProbeBench runs one nccl-tests benchmark with NCCL_DEBUG=INFO and returns the measured
// bandwidth, the transport NCCL picked (evidence from the same run) and a preliminary
// comparison with the bottleneck link. It skips (with the reason) when nccl-tests is
// missing, there is one GPU, or other processes use the GPUs (unless Force).
func ProbeBench(ctx context.Context, o BenchOptions) *report.Section {
	return benchSection(runBench(newFacts(ctx), o, nil))
}

func runBench(f *facts, bo BenchOptions, progress func(string)) *BenchRun {
	bo.fill()
	o := bo.Options
	run := &BenchRun{Options: o}
	if err := nccltest.Validate(f.ctx, &o); err != nil {
		run.Skipped = err.Error()
		return run
	}
	run.Options = o
	if o.GPUs < 2 {
		run.Skipped = "a single GPU: nothing to communicate with"
		return run
	}
	if _, ok := nccltest.Find(o.Op); !ok {
		run.Skipped = nccltest.Binary(o.Op) + " is not installed (gpudx setup nccl-tests builds nccl-tests)"
		return run
	}
	gpus := f.gpus()
	for _, g := range gpus {
		if g.Index < o.GPUs && len(g.Processes) > 0 {
			run.Busy = append(run.Busy, g.Index)
		}
	}
	t, _ := f.topology()
	nv, _ := f.nvlinks()
	run.Reference = nccltest.ExpectFor(t, gpus, nv, o.GPUs)
	run.NVLinkAll = run.Reference.Fabric == "NVLink"
	name, args := nccltest.Command(o)
	run.Command = strings.Join(append([]string{name}, args...), " ")
	if len(run.Busy) > 0 && !bo.Force {
		run.Skipped = fmt.Sprintf("processes are using GPU %s: a benchmark would disturb them and measure a shared fabric; rerun when the GPUs are idle, or pass --force", ui.Ranks(run.Busy))
		return run
	}
	if progress != nil {
		progress(fmt.Sprintf("running %s on %d GPUs…", run.Command, o.GPUs))
	}
	// Raise the per-command timeout for the whole run here (not inside nccltest.Run), so
	// the under-load sampler never races with the change.
	defer func(old time.Duration) { app.Opts.Timeout = old }(app.Opts.Timeout)
	app.Opts.Timeout = o.Timeout
	ro := o
	ro.Timeout = 0
	var load []PCIeLoad
	var wg sync.WaitGroup
	done := make(chan struct{})
	if needLoadCheck(gpus, o.GPUs) {
		wg.Add(1)
		go func() { defer wg.Done(); load = sampleUnderLoad(f.ctx, done, o.GPUs) }()
	}
	res, err := nccltest.Run(f.ctx, ro)
	close(done)
	wg.Wait()
	run.Load = load
	run.Result = res
	if err != nil {
		run.Error = err.Error()
	}
	return run
}

// needLoadCheck: a GPU below its max PCIe generation while idle should be re-checked
// while the benchmark loads it.
func needLoadCheck(gpus []smi.GPU, n int) bool {
	for _, g := range gpus {
		if g.Index < n && g.PCIe.Gen.OK() && g.PCIe.MaxGen.OK() && g.PCIe.Gen < g.PCIe.MaxGen {
			return true
		}
	}
	return false
}

// loadQuery is a field list used only for the under-load sample (its own fixture name).
const loadQuery = "index,pcie.link.gen.current,pcie.link.width.current,utilization.gpu"

// sampleUnderLoad reads the PCIe link while the benchmark runs: every 1.5 s until the
// GPUs are busy (or the run ends). Replay takes one sample.
func sampleUnderLoad(ctx context.Context, done <-chan struct{}, n int) []PCIeLoad {
	var best []PCIeLoad
	for i := 0; i < 8; i++ {
		if !runx.Replaying() {
			select {
			case <-done:
				return best
			case <-time.After(1500 * time.Millisecond):
			}
		}
		res, err := runx.Run(ctx, "nvidia-smi", "--query-gpu="+loadQuery, "--format=csv,noheader,nounits")
		if err != nil {
			return best
		}
		cur, busy := parseLoad(res.Stdout, n)
		if len(cur) > 0 {
			best = cur
		}
		if busy || runx.Replaying() {
			return best
		}
	}
	return best
}

func parseLoad(out string, n int) ([]PCIeLoad, bool) {
	var ls []PCIeLoad
	busy := true
	for _, line := range strings.Split(out, "\n") {
		f := strings.Split(line, ",")
		if len(f) < 4 {
			continue
		}
		var v [4]int64
		ok := true
		for i := range v {
			x, err := strconv.ParseInt(strings.TrimSpace(f[i]), 10, 64)
			if err != nil {
				ok = false
				break
			}
			v[i] = x
		}
		if !ok || int(v[0]) >= n {
			continue
		}
		ls = append(ls, PCIeLoad{GPU: int(v[0]), Gen: v[1], Width: v[2], Util: v[3]})
		if v[3] < 50 {
			busy = false
		}
	}
	return ls, busy && len(ls) > 0
}

// rowAt returns the result row of a size (nil if absent).
func rowAt(r *nccltest.Result, size int64) *nccltest.Row {
	if r == nil {
		return nil
	}
	for i := range r.Rows {
		if r.Rows[i].Size == size {
			return &r.Rows[i]
		}
	}
	return nil
}

func benchSection(run *BenchRun) *report.Section {
	s := &report.Section{ID: "bench", Title: "Benchmark"}
	if run.Command != "" {
		s.Source(strings.Join(nccltest.DebugEnv, " ") + " " + run.Command)
	}
	s.Data = run
	if run.Skipped != "" {
		s.Skipped = run.Skipped
		return s
	}
	r := run.Result
	s.Summary = fmt.Sprintf("%s on %d GPUs, %s to %s", run.Options.Op, run.Options.GPUs, run.Options.Min, run.Options.Max)
	if r == nil || len(r.Rows) == 0 {
		v := nccltest.Judge(orEmpty(r), run.Reference, false)
		f := report.Finding{Severity: report.Bad, Area: "nccl", Title: "The benchmark failed: " + firstLine(orStr(run.Error, v.Summary)), Detail: v.Explain}
		if r != nil {
			for _, e := range r.Errors {
				f.Evidence = append(f.Evidence, report.Evidence{Source: run.Command, Measured: e})
			}
		}
		f.Next = []report.Step{{Text: "run it by hand to see the full output", Cmd: "NCCL_DEBUG=INFO " + run.Command}}
		s.Add(f)
		return s
	}
	if r.Wrong > 0 {
		s.Add(report.Finding{Severity: report.Bad, Area: "nccl",
			Title:    fmt.Sprintf("%d wrong results: data was corrupted in flight", r.Wrong),
			Detail:   "nccl-tests checks every result; wrong values point at a bad GPU, link or memory",
			Evidence: []report.Evidence{{Source: run.Command, Measured: fmt.Sprintf("#wrong %d", r.Wrong), Expected: "0"}},
			Next:     []report.Step{{Text: "per-GPU health verdict", Cmd: "gpudx health"}}})
	}
	s.Add(nccltest.Interpret(r, run.Reference), nccltest.TransportFinding(r, run.NVLinkAll))
	t := report.NewTable("SIZE", "TIME", "ALGBW", "BUSBW", "OF REF")
	t.AlignRight = []int{0, 1, 2, 3, 4}
	for _, row := range r.Rows {
		b := row.Best()
		ref := report.Cell{Text: "-"}
		if run.Reference.LimitGB > 0 {
			ratio := b.BusBW / run.Reference.LimitGB
			ref = report.Cell{Text: fmt.Sprintf("%.0f%%", ratio*100)}
			if row.Size == r.PeakSize {
				ref.Severity = nccltest.Interpret(r, run.Reference).Severity
			}
		}
		t.RowCells(report.Cell{Text: nccltest.HumanSize(row.Size)}, report.Cell{Text: fmtTime(b.TimeUS)},
			report.Cell{Text: fmt.Sprintf("%.2f", b.AlgBW)}, report.Cell{Text: fmt.Sprintf("%.2f", b.BusBW)}, ref)
	}
	t.Caption = "GB/s, best of out-of-place and in-place"
	if run.Reference.LimitGB > 0 {
		t.Caption += fmt.Sprintf("; OF REF = busbw ÷ ≈%s GB/s (%s)", trimF(run.Reference.LimitGB), run.Reference.Desc)
	}
	s.AddTable(t)
	s.Notes = append(s.Notes, nccltest.AlgBusLine(r.Op, r.GPUs))
	return s
}

func fmtTime(us float64) string {
	switch {
	case us >= 1e6:
		return fmt.Sprintf("%.2f s", us/1e6)
	case us >= 1e3:
		return fmt.Sprintf("%.2f ms", us/1e3)
	}
	return fmt.Sprintf("%.0f µs", us)
}

func orEmpty(r *nccltest.Result) *nccltest.Result {
	if r == nil {
		return &nccltest.Result{}
	}
	return r
}

func orStr(a, b string) string {
	if a != "" {
		return a
	}
	return b
}
