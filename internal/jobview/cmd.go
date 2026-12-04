// Package jobview is `gpudx job`: one live screen per training job on this node: its
// ranks (process state, CPU, memory, data-loader workers), their GPUs (activity, power
// history, memory), progress and restarts, hardware health (Xid, ECC, DCGM), where the
// logs, error files, Flight Recorder dumps and metrics are, and what changed while you
// watched. It composes the job, hang, health and progress packages; it adds no new
// way of reading the node.
package jobview

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/charmbracelet/x/ansi"
	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/ui"
)

// NewCommand is `gpudx job [N]`.
func NewCommand() *cobra.Command {
	var o Options
	var once, watch bool
	var out report.Output
	cmd := &cobra.Command{
		Use:     "job [N]",
		GroupID: app.GroupAsk,
		Short:   "Everything about the running job, live: ranks, GPUs, logs, Xids, and what changed",
		Long: `A live terminal app for the jobs on this node, refreshed every 2 s:

  Jobs     every job on the node and the other GPU processes; Enter opens one
  Job      Stuck? (is it stepping), Sick? (Xid, ECC, row remapping, DCGM health, every
           30 s), and Who? Where? Back? when something is wrong, worded as gpudx hang
           words them; one row per rank (process state, CPU, GPU activity, memory, last
           step); where the logs, error files, dumps and metrics are; what changed.
           Enter describes a rank, l shows its log
  GPUs     every GPU coloured by the job that owns it, what each did over the last
           10 minutes (compute, spin, idle, stopped), its power and memory; t topology
  Events   everything that changed while you watched: a rank stopping, a GPU going
           from compute to spinning, an endpoint going silent, a restart, new errors in
           the log, a new Xid
  Log      the job's or a rank's log, following its end

Tab or 1-5 switch views, : takes a view's name, / filters, Esc goes back, ? lists every
key, q quits (the last screen stays on the terminal).

gpudx finds the jobs by itself: ranks by RANK/LOCAL_RANK (torchrun, DeepSpeed,
accelerate), OMPI_COMM_WORLD_RANK, PMI_RANK or SLURM_PROCID in their environment,
grouped by the launcher that started them; GPU processes without a rank (a plain
python train.py, an inference server) count as a job too. gpudx job N opens the N-th
job of the list (or the job a PID belongs to) directly.

Watching never touches the job: it reads /proc, nvidia-smi and the log, and probes the
ranks' metrics endpoints.

Not on a terminal (a pipe, a file), it prints one snapshot; with --watch it prints only
what changes, one line per event, so gpudx job --watch > job-events.txt keeps a record
of the job. --json gives the snapshot as JSON, or with --watch one JSON event per line.`,
		Example: `  gpudx job                         # live, until q (? lists the keys)
  gpudx job 2                       # the second job in the list (or: gpudx job PID)
  gpudx job --once                  # one snapshot, then exit
  gpudx job --watch > events.txt    # a line per change, for the record
  gpudx job --json | jq '.qa'       # the answers, for scripts and agents
  gpudx job -o job.md               # a snapshot to attach to a ticket`,
		Args: cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			if len(args) == 1 {
				n, err := strconv.Atoi(args[0])
				if err != nil || n <= 0 {
					return fmt.Errorf("job must be a number from the list or a PID, got %q", args[0])
				}
				o.Pick = n
			}
			ctx, stop := signal.NotifyContext(cmd.Context(), os.Interrupt, syscall.SIGTERM, syscall.SIGHUP)
			defer stop()
			tty := ui.IsTTY() && !app.Opts.JSON && out.Format == "" && out.Path == ""
			switch {
			case once || out.Path != "" || out.Format != "" || (!tty && !watch):
				return Snapshot(ctx, o, out)
			case tty:
				return runLive(ctx, o)
			default:
				return runWatch(ctx, o)
			}
		},
	}
	f := cmd.Flags()
	f.BoolVar(&once, "once", false, "print one snapshot and exit (the default when not on a terminal)")
	f.BoolVarP(&watch, "watch", "w", false, "keep watching; not on a terminal, print one line per change")
	f.DurationVarP(&o.Interval, "interval", "i", 2*time.Second, "time between refreshes")
	f.BoolVar(&o.NoHealth, "no-health", false, "skip the hardware health check (Sick?)")
	out.AddFlags(cmd)
	return cmd
}

// Snapshot prints one frame: the screen as text on a terminal or a pipe, or the report
// (--json, --format, -o).
func Snapshot(ctx context.Context, o Options, out report.Output) error {
	o.Sync = true
	w := newWatcher(o)
	v, err := w.tick(ctx)
	if err != nil {
		return err
	}
	if app.Opts.JSON || out.Format != "" || out.Path != "" {
		return report.Emit(Doc(v), out)
	}
	for _, l := range render(v, layout{Width: ui.Width(), NoCut: !ui.IsTTY()}) {
		ui.Println(l)
	}
	return nil
}

// RankOverview is `gpudx rank` without a number: the same snapshot.
func RankOverview(ctx context.Context, out report.Output) error {
	return Snapshot(ctx, Options{}, out)
}

// runWatch prints what changes, one line (or one JSON object) per event.
func runWatch(ctx context.Context, o Options) error {
	w := newWatcher(o)
	w.o.Sync = true // the first health check before the first lines: a log can't redraw
	printed := 0
	announced := ""
	sick := "" // the Sick? answer printed last: say it again once "checking…" resolves
	for {
		v, err := w.tick(ctx)
		w.o.Sync = false
		if err != nil {
			if ctx.Err() != nil {
				return nil
			}
			if errors.Is(err, job.ErrNoJob) {
				err = nil
			} else {
				return err
			}
		}
		state := ""
		switch {
		case v.Picker:
			state = "picker"
		case v.Waiting:
			state = "waiting"
		case v.Job != nil:
			state = "job " + strconv.Itoa(v.Job.ID)
		}
		if state != announced {
			announced = state
			switch {
			case v.Picker:
				if app.Opts.JSON {
					_ = ui.JSON(Doc(v))
				} else {
					for _, l := range render(v, layout{Width: ui.Width()}) {
						ui.Println(l)
					}
				}
				return fmt.Errorf("several jobs run here: pick one with gpudx job N --watch")
			case v.Waiting:
				emitEvent(Event{At: v.At, Sev: report.Info, Kind: "job", Text: "no job on this node yet: waiting for one"})
			case v.Job != nil:
				emitEvent(Event{At: v.At, Sev: report.Info, Kind: "job", Text: "watching " + describe(v.Job)})
				for _, q := range v.QA {
					emitEvent(Event{At: v.At, Sev: q.Severity, Kind: "now", Text: q.Q + " " + q.A})
					if q.Q == "Sick?" {
						sick = q.A
					}
				}
			}
			printed = v.EventsTotal
		} else if strings.HasPrefix(sick, "checking") {
			for _, q := range v.QA {
				if q.Q == "Sick?" && !strings.HasPrefix(q.A, "checking") {
					sick = q.A
					emitEvent(Event{At: v.At, Sev: q.Severity, Kind: "now", Text: q.Q + " " + q.A})
				}
			}
		}
		if n := v.EventsTotal - printed; n > 0 {
			evs := v.Events
			if n < len(evs) {
				evs = evs[len(evs)-n:]
			}
			for _, e := range evs {
				emitEvent(e)
			}
			printed = v.EventsTotal
		}
		select {
		case <-ctx.Done():
			return nil
		case <-time.After(w.o.Interval):
		}
	}
}

func emitEvent(e Event) {
	e.Text = cleanText(e.Text)
	if app.Opts.JSON {
		b, _ := jsonLine(e)
		ui.Println(b)
		return
	}
	ui.Println(eventText(e, true))
}

func jsonLine(v any) (string, error) {
	b, err := json.Marshal(v)
	return string(b), err
}

func stripANSI(s string) string { return ansi.Strip(s) }
