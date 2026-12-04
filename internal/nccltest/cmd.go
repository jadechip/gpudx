package nccltest

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/cli"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

// NewCommand returns `gpudx nccl` with the bench and compare subcommands.
func NewCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "nccl",
		Short: "Measure the GPU fabric with nccl-tests: bandwidth, transport, NVLink vs fallback",
		Long: `Runs NVIDIA's nccl-tests on this node's GPUs (one process, -g <gpus>), shows the bus
bandwidth per message size, which transport NCCL picked (NVLink P2P, shared memory, TCP
sockets, InfiniBand) and whether the result matches what the topology can deliver.

Needs the nccl-tests binaries (all_reduce_perf, ...): gpudx setup nccl-tests builds them
against the same NCCL your PyTorch uses. The benchmarks load the GPUs: do not run them
next to a training job.`,
		GroupID: app.GroupHealth,
	}
	cmd.AddCommand(newBench(), newCompare())
	return cmd
}

type common struct{ o Options }

// AddFlags registers the nccl-tests flags shared by `nccl bench`, `nccl compare` and
// `gpudx comm` (same letters as nccl-tests: -b -e -f -g -n -w) with the given defaults.
func AddFlags(cmd *cobra.Command, o *Options, min, max string, factor, iters, warmup int) {
	f := cmd.Flags()
	f.StringVar(&o.Op, "op", "all_reduce", "collective: "+strings.Join(Ops, ", "))
	f.StringVarP(&o.Min, "min", "b", min, "smallest message size (nccl-tests -b)")
	f.StringVarP(&o.Max, "max", "e", max, "largest message size (nccl-tests -e)")
	f.IntVarP(&o.Factor, "factor", "f", factor, "size multiplication factor between steps (nccl-tests -f)")
	f.IntVarP(&o.GPUs, "gpus", "g", 0, "number of GPUs to use (nccl-tests -g; default: all)")
	itersHelp, warmHelp := "timed iterations per size (nccl-tests -n)", "warmup iterations per size (nccl-tests -w)"
	if iters == 0 {
		itersHelp += "; unset: nccl-tests' own default (20)"
	}
	if warmup == 0 {
		warmHelp += "; unset: nccl-tests' own default"
	}
	f.IntVarP(&o.Iters, "iters", "n", iters, itersHelp)
	f.IntVarP(&o.Warmup, "warmup", "w", warmup, warmHelp)
}

func (c *common) flags(cmd *cobra.Command, min, max string) { AddFlags(cmd, &c.o, min, max, 2, 0, 0) }

// prepare validates flags and returns the options plus the run timeout.
func (c *common) prepare(cmd *cobra.Command) (Options, error) {
	o := c.o
	if err := Validate(cmd.Context(), &o); err != nil {
		return o, err
	}
	if f := cmd.Flag("timeout"); f == nil || !f.Changed {
		o.Timeout = 10 * time.Minute // a sweep to 1 GiB over TCP sockets takes minutes
	}
	return o, nil
}

// Validate checks benchmark options and fills in the GPU count (0 = all visible GPUs).
func Validate(ctx context.Context, o *Options) error {
	o.Op = strings.TrimSuffix(o.Op, "_perf")
	if o.Op == "" {
		o.Op = "all_reduce"
	}
	if !ValidOp(o.Op) {
		return fmt.Errorf("unknown --op %q (one of: %s)", o.Op, strings.Join(Ops, ", "))
	}
	lo, err := ParseSize(o.Min)
	if err != nil {
		return err
	}
	hi, err := ParseSize(o.Max)
	if err != nil {
		return err
	}
	if lo > hi {
		return fmt.Errorf("--min %s is larger than --max %s", o.Min, o.Max)
	}
	if o.Factor < 0 || o.Factor == 1 {
		return fmt.Errorf("--factor must be 2 or more")
	}
	if o.Iters < 0 || o.Warmup < 0 {
		return fmt.Errorf("--iters and --warmup must not be negative")
	}
	n, err := GPUCount(ctx)
	if err != nil {
		return fmt.Errorf("cannot count GPUs (nvidia-smi -L): %w", err)
	}
	if o.GPUs == 0 {
		o.GPUs = n
	}
	if o.GPUs > n {
		return fmt.Errorf("--gpus %d but only %d GPU(s) visible", o.GPUs, n)
	}
	if o.GPUs < 1 {
		return fmt.Errorf("no GPUs visible")
	}
	return nil
}

func missing(op string) error {
	if app.Opts.JSON {
		_ = ui.JSON(map[string]string{"error": Binary(op) + " not installed", "fix": "gpudx setup nccl-tests"})
		return cli.Exit(2)
	}
	ui.Finding(ui.Bad, "%s is not installed, so the fabric cannot be benchmarked", Binary(op))
	ui.Printf("  %s\n", "nccl-tests is NVIDIA's NCCL benchmark suite; it is built from source against your NCCL.")
	ui.Hint("gpudx setup nccl-tests --dry-run     shows the build plan; drop --dry-run to run it")
	return cli.Exit(2)
}

// BenchReport is the JSON output of `nccl bench`.
type BenchReport struct {
	Result         *Result         `json:"result"`
	Expectation    Expectation     `json:"expectation"`
	Verdict        Verdict         `json:"verdict"`
	Interpretation report.Finding  `json:"interpretation"`
	Transport      *report.Finding `json:"transport,omitempty"`
}

func newBench() *cobra.Command {
	var c common
	var env []string
	cmd := &cobra.Command{
		Use:   "bench",
		Short: "Benchmark one collective and compare its bandwidth with the topology",
		Long: `Runs <op>_perf -b <min> -e <max> -f <factor> -g <gpus> [-n iters] [-w warmup] with
NCCL_DEBUG=INFO, so the transport NCCL picked (P2P, shared memory, sockets, InfiniBand)
and why comes from the same run, then prints size | time | algbw | busbw with bars.

algbw is message size ÷ time; busbw ("bus bandwidth") rescales it by the collective's
traffic pattern (× 2(n−1)/n for all_reduce) so it can be compared with a link: ring
all-reduce busbw approaches ~75–85% of the slowest link's per-direction bandwidth
(NVLink links × speed, or the PCIe generation × lanes). The comparison is a preliminary
rule of thumb. On 2× A100 joined by 12 NVLinks (300 GB/s) all_reduce reaches ~230 GB/s
at 1 GB; on 4× A100 PCIe (Gen4 x16, 31.5 GB/s) ~18 GB/s with P2P, ~4 GB/s through
shared memory.

To find out why it is slow, run gpudx comm.`,
		Example: `  gpudx nccl bench                          # all_reduce, 8 MiB to 1 GiB, all GPUs
  gpudx nccl bench -b 8M -e 1G -f 2 -g 4    # the nccl-tests flags, same letters
  gpudx nccl bench --op all_gather -n 50 -w 5
  gpudx nccl bench --env NCCL_P2P_LEVEL=SYS   # try a setting
  gpudx nccl bench --json | jq .interpretation`,
		RunE: func(cmd *cobra.Command, args []string) error {
			o, err := c.prepare(cmd)
			if err != nil {
				return err
			}
			if _, ok := Find(o.Op); !ok {
				return missing(o.Op)
			}
			o.Env = env
			ctx := cmd.Context()
			if !app.Opts.JSON {
				name, a := Command(o)
				ui.Printf("%s\n", ui.Dim(fmt.Sprintf("running %s %s on %d GPU(s)…", name, strings.Join(a, " "), o.GPUs)))
			}
			res, runErr := Run(ctx, o)
			exp := ExpectSMI(ctx, o.GPUs)
			if res == nil {
				return runErr
			}
			v := Judge(res, exp, len(env) > 0)
			if app.Opts.JSON {
				rep := BenchReport{Result: res, Expectation: exp, Verdict: v, Interpretation: Interpret(res, exp)}
				if len(res.Rows) > 0 {
					tf := TransportFinding(res, exp.Fabric == "NVLink")
					rep.Transport = &tf
				}
				if err := ui.JSON(rep); err != nil {
					return err
				}
			} else {
				RenderBench(res, exp, v)
			}
			if v.Level == ui.Bad && v.Hard() { // the bandwidth ratio alone is only preliminary
				return cli.Exit(2)
			}
			return nil
		},
	}
	c.flags(cmd, "8M", "1G")
	cmd.Flags().StringArrayVar(&env, "env", nil, "extra environment for NCCL, e.g. --env NCCL_P2P_LEVEL=SYS (repeatable)")
	return cmd
}

// RenderBench prints a bench result: the verdict when something is broken, the
// preliminary comparison with the reference link, the transport with NCCL's own
// evidence, and the per-size table.
func RenderBench(r *Result, e Expectation, v Verdict) {
	if len(r.Rows) == 0 {
		ui.Finding(v.Level, "%s on %d GPU(s): %s", r.Op, r.GPUs, v.Summary)
		if v.Explain != "" {
			ui.Printf("  %s\n", v.Explain)
		}
		for _, e := range r.Errors {
			ui.Printf("  %s\n", ui.C(ui.Bad, e))
		}
		ui.Hint("rerun with -v to see the command, or run it by hand: %s", r.Command)
		return
	}
	s := &report.Section{}
	if v.Level == ui.Bad && v.Hard() { // wrong results, NVLink not used: the headline
		s.Add(report.Finding{Severity: report.Bad, Title: fmt.Sprintf("%s on %d GPU(s): %s", r.Op, r.GPUs, v.Summary), Detail: v.Explain})
	}
	s.Add(Interpret(r, e), TransportFinding(r, e.Fabric == "NVLink"))
	(&report.Doc{Sections: []*report.Section{s}}).PrintWith(report.TextOptions{Evidence: true, NoTitle: true})
	var kv [][2]string
	if r.NCCLVersion != "" {
		kv = append(kv, [2]string{"NCCL", r.NCCLVersion})
	}
	if len(r.Env) > 0 {
		kv = append(kv, [2]string{"env", strings.Join(r.Env, " ")})
	}
	if len(kv) > 0 {
		ui.KV(kv...)
	}
	ui.Println()
	scale := e.LimitGB
	if scale < r.PeakBusBW {
		scale = r.PeakBusBW
	}
	lvl := ui.Info
	if f := Interpret(r, e); f.Severity != report.None {
		lvl = f.Severity.Level()
	}
	tb := ui.NewTable("SIZE", "TIME", "ALGBW", "BUSBW", "").AlignRight(0, 1, 2, 3).Compact()
	for _, row := range r.Rows {
		b := row.Best()
		l := ui.Info
		if row.Size == r.PeakSize {
			l = lvl
		}
		tb.Row(HumanSize(row.Size), fmtTime(b.TimeUS), fmt.Sprintf("%.1f", b.AlgBW), fmt.Sprintf("%.1f", b.BusBW), ui.Bar(b.BusBW, scale, 30, l))
	}
	cap := "GB/s; best of out-of-place and in-place"
	if e.LimitGB > 0 {
		cap += fmt.Sprintf("; bars to the ≈%s GB/s reference (%s)", trimF(e.LimitGB), e.Desc)
	}
	if r.AvgBusBW > 0 {
		cap += fmt.Sprintf("; avg busbw %.1f", r.AvgBusBW)
	}
	tb.Caption(cap + "\n" + AlgBusLine(r.Op, r.GPUs))
	tb.Print()
	if r.GPUs > 1 {
		ui.Hint("gpudx comm     why: topology, links, P2P, NCCL settings, and experiments that pin down the cause")
	}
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

// Variant is one run of `nccl compare`.
type Variant struct {
	Label string   `json:"label"`
	Env   []string `json:"env"`
}

// CompareVariants are the base runs: default, no P2P, and no P2P + no SHM. Compare adds
// P2PLevelSys after the default when NCCL did not use P2P although CUDA allows it.
var CompareVariants = []Variant{
	{Label: "default", Env: nil},
	{Label: "NCCL_P2P_DISABLE=1", Env: []string{"NCCL_P2P_DISABLE=1"}},
	{Label: "+ NCCL_SHM_DISABLE=1", Env: []string{"NCCL_P2P_DISABLE=1", "NCCL_SHM_DISABLE=1"}},
}

// P2PLevelSys lets NCCL use P2P over any PCIe path, including through the CPU.
var P2PLevelSys = Variant{Label: "NCCL_P2P_LEVEL=SYS", Env: []string{"NCCL_P2P_LEVEL=SYS"}}

// CompareRow is one variant's outcome.
type CompareRow struct {
	Variant   Variant   `json:"variant"`
	Transport Transport `json:"transport"`
	PeakBusBW float64   `json:"peak_busbw_gbs"`
	PeakSize  int64     `json:"peak_size_bytes"`
	Slowdown  float64   `json:"slowdown"` // default peak / this peak (< 1: faster than default)
	Wrong     int64     `json:"wrong"`
	Error     string    `json:"error,omitempty"`
}

// CompareReport is the JSON output of `nccl compare`.
type CompareReport struct {
	Op          string       `json:"op"`
	GPUs        int          `json:"gpus"`
	Expectation Expectation  `json:"expectation"`
	Rows        []CompareRow `json:"rows"`
	P2POK       *bool        `json:"cuda_p2p_ok,omitempty"` // nvidia-smi topo -p2p r: OK for every pair
}

func newCompare() *cobra.Command {
	var c common
	cmd := &cobra.Command{
		Use:   "compare",
		Short: "Run one collective with P2P, then shared memory, then TCP, and compare",
		Long: `Runs the same benchmark several times:

  default                                  NCCL picks (NVLink P2P on an NVLink node)
  NCCL_P2P_LEVEL=SYS                       only when NCCL did not pick P2P although CUDA
                                           allows it (nvidia-smi topo -p2p r): P2P over
                                           any PCIe path, even through the CPU
  NCCL_P2P_DISABLE=1                       no GPU-to-GPU path: through host shared memory
  NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1    no shared memory either: TCP sockets

and prints one table with the transport, the peak bus bandwidth and how each compares with
the default. It shows what a silently misconfigured job looks like: 100% GPU utilisation,
a fraction of the speed.`,
		Example: `  gpudx nccl compare
  gpudx nccl compare --op all_gather -e 256M
  gpudx nccl compare --json`,
		RunE: func(cmd *cobra.Command, args []string) error {
			o, err := c.prepare(cmd)
			if err != nil {
				return err
			}
			if _, ok := Find(o.Op); !ok {
				return missing(o.Op)
			}
			if o.GPUs < 2 {
				return fmt.Errorf("compare needs at least 2 GPUs")
			}
			ctx := cmd.Context()
			rep := Compare(ctx, o, func(i int, v Variant) {
				if !app.Opts.JSON {
					ui.Printf("%s\n", ui.Dim(fmt.Sprintf("[%d] %s…", i+1, v.Label)))
				}
			})
			if app.Opts.JSON {
				return ui.JSON(rep)
			}
			RenderCompare(rep)
			if rep.Rows[0].Error != "" {
				return cli.Exit(2)
			}
			return nil
		},
	}
	c.flags(cmd, "8M", "512M")
	return cmd
}

// Compare runs every variant. progress (optional) is called before each run.
func Compare(ctx context.Context, o Options, progress func(int, Variant)) *CompareReport {
	rep := &CompareReport{Op: o.Op, GPUs: o.GPUs, Expectation: ExpectSMI(ctx, o.GPUs)}
	variants := append([]Variant(nil), CompareVariants...)
	var base float64
	for i := 0; i < len(variants); i++ {
		v := variants[i]
		if progress != nil {
			progress(i, v)
		}
		oo := o
		oo.Env = v.Env
		res, err := Run(ctx, oo)
		row := CompareRow{Variant: v}
		if res != nil {
			row.Transport, row.PeakBusBW, row.PeakSize, row.Wrong = res.MainTransport(), res.PeakBusBW, res.PeakSize, res.Wrong
		}
		if err != nil {
			row.Error = err.Error()
		}
		if i == 0 {
			base = row.PeakBusBW
			if c := row.Transport.Class; err == nil && c != "" && c != "P2P" && c != "NVLS" {
				if m, perr := smi.P2P(ctx, "r"); perr == nil {
					ok := m.AllOK(o.GPUs)
					rep.P2POK = &ok
					if ok {
						variants = append(variants[:1], append([]Variant{P2PLevelSys}, variants[1:]...)...)
					}
				}
			}
		}
		if row.PeakBusBW > 0 && base > 0 {
			row.Slowdown = base / row.PeakBusBW
		}
		rep.Rows = append(rep.Rows, row)
	}
	return rep
}

// Row returns the row of a variant by label (nil if it did not run).
func (rep *CompareReport) Row(label string) *CompareRow {
	for i := range rep.Rows {
		if rep.Rows[i].Variant.Label == label {
			return &rep.Rows[i]
		}
	}
	return nil
}

// RenderCompare prints the comparison table and the plain-words explanation.
func RenderCompare(rep *CompareReport) {
	nvl := rep.Expectation.Fabric == "NVLink"
	d := rep.Rows[0]
	if d.Error != "" {
		ui.Finding(ui.Bad, "The default run failed: %s", d.Error)
	} else {
		var parts []string
		for _, r := range rep.Rows[1:] {
			if r.PeakBusBW > 0 && r.Variant.Label != P2PLevelSys.Label && r.Transport.Class != d.Transport.Class && r.Slowdown > 1.05 {
				parts = append(parts, fmt.Sprintf("%s GB/s %s (%s)", trimF(r.PeakBusBW), shortVia(r.Transport), fmtX(r.Slowdown)))
			}
		}
		lvl := ui.Good
		if c := d.Transport.Class; c != "P2P" && c != "NVLS" {
			lvl = ui.Info
		}
		head := fmt.Sprintf("%s: %s GB/s via %s by default", rep.Op, trimF(d.PeakBusBW), d.Transport.Name)
		if nvl && d.Transport.Class != "P2P" && d.Transport.Class != "NVLS" {
			lvl = ui.Bad
			head += " — NVLink is NOT used by default"
		}
		if len(parts) > 0 {
			head += "; slower paths: " + strings.Join(parts, ", ")
		}
		ui.Finding(lvl, "%s", head)
		if s := rep.Row(P2PLevelSys.Label); s != nil && s.Error == "" && s.PeakBusBW > 0 {
			gain := s.PeakBusBW / d.PeakBusBW
			switch {
			case s.Wrong > 0:
				ui.Finding(ui.Bad, "NCCL_P2P_LEVEL=SYS gave %d WRONG results: P2P through this platform's host bridges corrupts data; keep NCCL's default", s.Wrong)
			case gain >= 1.2 && s.Transport.Class == "P2P":
				l := ui.Warn
				if gain >= 2 {
					l = ui.Bad
				}
				ui.Finding(l, "NCCL skipped P2P although CUDA allows it: NCCL_P2P_LEVEL=SYS reached %s GB/s via %s, %s faster, with correct results",
					trimF(s.PeakBusBW), s.Transport.Name, fmtX(gain))
				ui.Printf("  %s\n", ui.Dim("NCCL's default stops P2P at shorter PCIe paths; validate on your platform before exporting NCCL_P2P_LEVEL=SYS for jobs"))
			default:
				ui.Finding(ui.Info, "NCCL_P2P_LEVEL=SYS: %s GB/s via %s (%s): P2P over this path is no faster, NCCL's default is fine",
					trimF(s.PeakBusBW), orQ(s.Transport.Name), fmtX(gain))
			}
		}
	}
	ui.Println()
	max := 0.0
	for _, r := range rep.Rows {
		if r.PeakBusBW > max {
			max = r.PeakBusBW
		}
	}
	t := ui.NewTable("RUN", "TRANSPORT", "PEAK BUSBW", "", "VS DEFAULT").AlignRight(2, 4)
	for i, r := range rep.Rows {
		lvl := ui.Info
		if i == 0 {
			lvl = ui.Good
		}
		tr := r.Transport.Name
		if tr == "" {
			tr = ui.Dim("?")
		} else {
			tr += ui.Dim(" (" + shortVia(r.Transport) + ")")
		}
		peak, vs := "-", "-"
		switch {
		case r.Error != "":
			peak = ui.C(ui.Bad, "failed")
		case r.PeakBusBW > 0:
			peak = fmt.Sprintf("%s GB/s", trimF(r.PeakBusBW))
			switch {
			case i == 0:
				vs = "1×"
			case r.Slowdown > 0.95 && r.Slowdown < 1.05:
				vs = "≈ same"
			case r.Slowdown >= 1:
				vs = fmtX(r.Slowdown) + " slower"
			default:
				vs = ui.C(ui.Good, fmtX(1/r.Slowdown)+" faster")
			}
			if r.Wrong > 0 {
				vs += " " + ui.C(ui.Bad, fmt.Sprintf("%d wrong", r.Wrong))
			}
		}
		t.Row(r.Variant.Label, tr, peak, ui.Bar(r.PeakBusBW, max, 24, lvl), vs)
	}
	ref := rep.Expectation.Desc
	if rep.Expectation.LimitGB > 0 {
		ref = fmt.Sprintf("reference ≈%s GB/s (%s)", trimF(rep.Expectation.LimitGB), rep.Expectation.Desc)
	}
	t.Caption(fmt.Sprintf("%s, %d GPUs, peak at %s; %s", rep.Op, rep.GPUs, sizeOfPeak(rep), ref))
	t.Print()
	ui.Println()
	if nvl {
		ui.Println("In plain words: NVLink is a private door between the GPUs. Turn off P2P and NCCL")
		ui.Println("copies every message through host shared memory, crossing PCIe twice. Turn off shared")
		ui.Println("memory too and it falls back to TCP sockets through the kernel network stack.")
	} else {
		ui.Println("In plain words: P2P sends data straight between GPUs over PCIe; shared memory bounces")
		ui.Println("it through host RAM; sockets push it through the kernel network stack.")
	}
	ui.Println("A job that silently lands on a slow path still shows 100% GPU utilisation, just slower.")
	for _, r := range rep.Rows {
		if r.Error != "" {
			ui.Printf("%s %s: %s\n", ui.Icon(ui.Bad), r.Variant.Label, r.Error)
		}
	}
	ui.Hint("check what your job uses: NCCL_DEBUG=INFO, then look for \"via P2P\" / \"via SHM\" / \"via NET\" in its log")
	ui.Hint("gpudx comm     the full diagnosis: topology, links, P2P matrix, NCCL settings")
}

func orQ(s string) string {
	if s == "" {
		return "?"
	}
	return s
}

func sizeOfPeak(rep *CompareReport) string {
	var m int64
	for _, r := range rep.Rows {
		if r.PeakSize > m {
			m = r.PeakSize
		}
	}
	if m == 0 {
		return "?"
	}
	return HumanSize(m)
}

func shortVia(t Transport) string {
	switch t.Class {
	case "P2P":
		return "GPU-to-GPU P2P"
	case "SHM":
		return "shared memory"
	case "NET/Socket":
		return "TCP sockets"
	case "NET/IB":
		return "InfiniBand"
	case "":
		return "?"
	}
	return t.Class
}

func fmtX(x float64) string {
	switch {
	case x <= 0:
		return "-"
	case x < 10:
		return fmt.Sprintf("%.1f×", x)
	}
	return fmt.Sprintf("%.0f×", x)
}
