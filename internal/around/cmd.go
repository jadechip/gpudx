package around

import (
	"time"

	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/prom"
	"github.com/jadechip/gpudx/internal/report"
)

// NewCommand is `gpudx around TIME [LOG...]`.
func NewCommand() *cobra.Command {
	var out report.Output
	o := Options{}
	cmd := &cobra.Command{
		Use:     "around TIME [LOG...]",
		GroupID: app.GroupAsk,
		Short:   "What happened around a time? logs, restarts, GPU metrics and processes, in order",
		Long: `Answer "what happened around 07:26 when throughput dropped?" by putting every source
on one timeline for a window around TIME:

  logs        incident events (exceptions, watchdog timeouts, exits, restarts, resumes),
              notable raw lines, and steps/s before vs after TIME from the step lines
  Prometheus  per-GPU DCGM metrics (util, power, memory, clocks, temperature, Xid, PCIe
              replays, PROF_* if present) as sparklines with TIME marked and changes
              detected; scrape targets that stopped answering (up); the job's own metrics
              found by name (*_total counters as rates, *_last_step, checkpoints, resumes)
  kernel      Xid, OOM-kill and PCIe messages (journalctl -k / dmesg -T, if readable)
  processes   GPU-job processes that started in the window (ps; secrets redacted)

TIME is 07:26, 07:26:40, "2026-11-20 07:26" or RFC3339. Times without a zone are UTC (the
clock GPU nodes and their logs use); the date comes from the logs, else today.
Prometheus: --prom URL, else $GPUDX_PROMETHEUS, else http://127.0.0.1:9090 if it answers.`,
		Example: `  gpudx around 07:26 logs/job.log
  gpudx around "2026-11-20 09:47" --window 15m logs/
  gpudx around 10:22 job.log --metric 'sum(rate(trainer_samples_total[30s]))' -o around.html`,
		Args: cobra.MinimumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			o.Time, o.Paths = args[0], args[1:]
			doc, _, err := Investigate(cmd.Context(), o)
			if err != nil {
				return err
			}
			return report.Emit(doc, out)
		},
	}
	f := cmd.Flags()
	f.DurationVarP(&o.Window, "window", "w", 5*time.Minute, "how far before and after TIME to look")
	f.StringVar(&o.PromURL, "prom", "", "Prometheus URL (default $"+prom.EnvURL+", else http://127.0.0.1:9090 if it answers)")
	f.StringArrayVar(&o.Metrics, "metric", nil, "extra PromQL to chart over the window (repeatable)")
	out.AddFlags(cmd)
	return cmd
}
