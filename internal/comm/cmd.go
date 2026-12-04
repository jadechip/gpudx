package comm

import (
	"fmt"
	"os"
	"strings"

	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/cli"
	"github.com/jadechip/gpudx/internal/nccltest"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/ui"
)

// NewCommand is `gpudx comm`.
func NewCommand() *cobra.Command {
	var o Options
	var out report.Output
	var env []string
	cmd := &cobra.Command{
		Use:     "comm",
		GroupID: app.GroupAsk,
		Short:   "Why is GPU communication slow? PCIe, NVLink, NCCL or network",
		Long: `Answers "why is GPU communication slower than expected?" with evidence:

  Topology     how the GPUs, CPUs and NICs are wired (nvidia-smi topo -m), RDMA devices
  Links        PCIe generation/width now vs max, replays; NVLink state and errors
  P2P          what CUDA allows between every GPU pair (nvidia-smi topo -p2p r / w)
  NCCL         the NCCL_* settings in effect and the NCCL version
  Benchmark    a quick nccl-tests run with NCCL_DEBUG=INFO, so the transport NCCL
               picked (P2P, SHM, NET) and why is evidence from the same run, compared
               with the bottleneck link (preliminary: busbw is not raw link bandwidth)
  Experiments  when something looks off, one size is rerun with a changed setting
               (e.g. NCCL_P2P_LEVEL=SYS) to tell NCCL configuration from hardware

The benchmark loads the GPUs for a few seconds; it is skipped when other processes use
them (--force runs it anyway). Nothing is changed on the system: fixes are printed as
next steps, marked when they change a job's settings.`,
		Example: `  gpudx comm                                  # the full diagnosis, ~15 s
  gpudx comm --no-bench                       # static checks only, no GPU load
  gpudx comm -b 8M -e 1G -f 2 -g 4            # your own sweep (nccl-tests flags)
  gpudx comm --op all_gather -n 20 -w 5
  gpudx comm -o comm.html                     # shareable report (also .md, .json)`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			o.Bench.Env = env
			if f := cmd.Flag("timeout"); f != nil && f.Changed {
				o.Bench.Timeout = app.Opts.Timeout
			}
			if !app.Opts.JSON && out.Format == "" {
				o.Progress = func(s string) { fmt.Fprintln(os.Stderr, ui.Dim(s)) }
			}
			if o.Bench.Op != "" && !nccltest.ValidOp(o.Bench.Op) {
				return fmt.Errorf("unknown --op %q (one of: %s)", o.Bench.Op, strings.Join(nccltest.Ops, ", "))
			}
			doc := Investigate(cmd.Context(), o)
			if err := report.Emit(doc, out); err != nil {
				return err
			}
			if doc.ExitCode() != 0 {
				return cli.Exit(doc.ExitCode())
			}
			return nil
		},
	}
	nccltest.AddFlags(cmd, &o.Bench.Options, DefaultMin, DefaultMax, DefaultFactor, DefaultIters, DefaultWarmup)
	f := cmd.Flags()
	f.BoolVar(&o.NoBench, "no-bench", false, "static checks only: no benchmark, no GPU load")
	f.BoolVar(&o.NoTry, "no-try", false, "do not run experiments (reruns with changed NCCL settings)")
	f.BoolVar(&o.Bench.Force, "force", false, "benchmark even when other processes use the GPUs")
	f.StringArrayVar(&env, "env", nil, "extra NCCL setting for the benchmark, e.g. --env NCCL_P2P_LEVEL=SYS (repeatable)")
	out.AddFlags(cmd)
	return cmd
}
