package progress

import (
	"fmt"
	"os"
	"time"

	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/cli"
	"github.com/jadechip/gpudx/internal/logs"
	"github.com/jadechip/gpudx/internal/prom"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/ui"
)

const defaultWait = 5 * time.Minute

// NewCommand is `gpudx progress [LOG...]`.
func NewCommand() *cobra.Command {
	var out report.Output
	var ckpt, promURL string
	var wait time.Duration
	var pick int
	cmd := &cobra.Command{
		Use:     "progress [LOG...|-]",
		GroupID: app.GroupAsk,
		Short:   "Is training progressing? Did it restart, why, and from which checkpoint?",
		Long: `Answer "is training progressing?" from the job's logs: every attempt (torchrun
restart) with where it resumed, its first and last step, steps/s and step time, and how
it ended (exception on rank N, NCCL watchdog timeout, SIGTERM, still running, finished).

Each restart's resume step is checked against the newest checkpoint known before the
failure (from "saved checkpoint" log lines, --ckpt DIR, or Prometheus *checkpoint_step),
and the steps redone are counted. The verdict is progressing, stalled ("no step for 4m,
normally every 10 s"), slowed, finished or failed; an old log is reported as historical.
Prometheus progress metrics (*_last_step) are used as extra evidence when available.

--wait verifies a recovery: it follows the log (and Prometheus) until steps advance past
the current last step by at least two log intervals, then exits 0; it exits 1 if that
does not happen within the duration (default 5m).`,
		Example: `  gpudx progress logs/job.log
  gpudx progress --ckpt /state/ckpt logs/job.log
  gpudx progress --wait=10m logs/job.log      # after a restart: is it training again?`,
		RunE: func(cmd *cobra.Command, args []string) error {
			ctx := cmd.Context()
			waitSet := cmd.Flags().Changed("wait")
			// "--wait 2m LOG": pflag gives "2m" to the paths; take it back.
			if waitSet && wait == defaultWait && len(args) > 0 {
				if d, err := time.ParseDuration(args[0]); err == nil {
					if _, serr := os.Stat(args[0]); serr != nil {
						wait, args = d, args[1:]
					}
				}
			}
			paths := args
			var notes []string
			switch {
			case len(paths) > 0:
			case LiveJob != nil:
				var jerr error
				if paths, notes, jerr = LiveJob(ctx, pick); jerr != nil && pick != 0 {
					return jerr // --job N that does not exist
				}
			case DiscoverLogs != nil:
				paths = DiscoverLogs(ctx)
			}
			var ls []*logs.Log
			var err error
			switch {
			case len(paths) == 1 && paths[0] == "-": // stdin only when asked: ssh sessions have a pipe there that never ends
				ls, err = logs.Read(nil, os.Stdin)
				paths = nil
			case len(paths) > 0:
				ls, err = logs.Read(paths, nil)
			}
			if err != nil {
				return err
			}
			client, perr := prom.Discover(ctx, promURL)
			if perr != nil && promURL != "" {
				return perr
			}
			if len(ls) == 0 && client == nil {
				return fmt.Errorf("no logs to read: pass the job's log files (and/or --prom URL for its metrics)")
			}
			opts := Options{CkptDir: ckpt, Prom: client}
			rep := Analyze(ctx, ls, opts)
			var res WaitResult
			if waitSet {
				if !app.Opts.JSON && out.Format == "" {
					from, _ := rep.WaitStart()
					fmt.Fprintln(os.Stderr, ui.Dim(fmt.Sprintf("waiting up to %s for step ≥ %d (now %d)…", ui.Dur(wait), from+2*max(1, rep.logEvery()), from)))
				}
				res = Wait(ctx, rep, client, wait, 0)
				// Report the job as it is now (the wait may have seen a restart and resume).
				if len(paths) > 0 {
					if ls2, err := logs.Read(paths, nil); err == nil {
						rep = Analyze(ctx, ls2, opts)
					}
				}
			}
			doc := buildDoc(rep, perr)
			if len(doc.Sections) > 0 {
				doc.Sections[0].Notes = append(notes, doc.Sections[0].Notes...)
			}
			if waitSet {
				sev := report.OK
				if !res.OK {
					sev = report.Bad
				}
				ws := &report.Section{ID: "progress-wait", Title: "Recovery check (--wait)", Data: res}
				ws.Add(report.Finding{Severity: sev, Area: "job", Title: res.Text, Evidence: []report.Evidence{{Source: res.Source, Measured: fmt.Sprintf("step %d", res.Reached), Expected: fmt.Sprintf("≥ %d", res.Target)}}})
				doc.Add(ws)
				if len(doc.QA) > 0 {
					doc.QA[0] = report.QA{Q: "Progressing?", A: res.Text, Severity: sev}
				}
			}
			eerr := report.Emit(doc, out)
			if waitSet && !res.OK {
				return cli.Exit(1)
			}
			return eerr
		},
	}
	f := cmd.Flags()
	f.StringVar(&ckpt, "ckpt", "", "checkpoint directory: files with step numbers in their names and their times")
	f.StringVar(&promURL, "prom", "", "Prometheus URL (default $"+prom.EnvURL+", else http://127.0.0.1:9090 if it answers)")
	f.DurationVar(&wait, "wait", defaultWait, "follow the log until training progresses again, or exit 1 after this long")
	f.Lookup("wait").NoOptDefVal = defaultWait.String()
	f.IntVar(&pick, "job", 0, "with several jobs on this node and no LOG: which one (its number in gpudx job, or a launcher or rank PID)")
	out.AddFlags(cmd)
	return cmd
}

func buildDoc(rep *Report, perr error) *report.Doc {
	sec := Section(rep)
	doc := report.New("Is training progressing?")
	doc.Command = "gpudx progress"
	doc.Subtitle = sec.Summary
	sec.Summary = ""
	doc.QA, sec.QA = sec.QA, nil
	doc.Add(sec)
	if perr != nil {
		sec.Notes = append(sec.Notes, "no Prometheus evidence: "+perr.Error())
	}
	return doc
}
