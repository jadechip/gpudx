package health

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/cli"
	"github.com/jadechip/gpudx/internal/dcgm"
	"github.com/jadechip/gpudx/internal/ui"
)

// NewCommand returns `gpudx health`.
func NewCommand() *cobra.Command {
	var diag int
	var force bool
	cmd := &cobra.Command{
		Use:   "health",
		Short: "Per-GPU health verdict: OK, MONITOR, RESET GPU, DRAIN NODE or RMA",
		Long: `Combines every health signal for each GPU into one verdict with the reason:

  DCGM       dcgmi health -c (only sees what happened after "dcgmi health -s a")
  ECC        uncorrectable (DBE) / correctable (SBE) memory errors
  ROW REMAP  row remapping (A100+) or retired pages (older GPUs): pending, failed
  XID        Xid errors from the kernel log, or DCGM's last-Xid field when it is not readable
  THROTTLE   hardware slowdown, thermal and power-brake clock events
  NVLINK     links down, CRC / replay / recovery error counters
  PCIE       link generation and width vs what the slot supports, replay counter

Verdicts: OK < MONITOR < RESET GPU < DRAIN NODE < RMA. Exit status 2 when any GPU needs a
reset or worse.

--diag N also runs DCGM's active diagnostics (dcgmi diag -r N). Level 1 takes seconds and
is safe on a busy node; levels 2 (a few minutes) and 3 (about 30 minutes) load the GPUs
fully and need them idle: drain the node first.`,
		Example: `  gpudx health                 # verdict table for every GPU
  gpudx health --diag 1        # plus DCGM's quick software/deployment checks
  gpudx health --diag 3        # full hardware stress test (GPUs must be idle)
  gpudx health --json | jq '.gpus[] | select(.verdict != "OK")'`,
		GroupID: app.GroupHealth,
		RunE: func(cmd *cobra.Command, args []string) error {
			if diag < 0 || diag > 4 {
				return fmt.Errorf("--diag must be 1, 2, 3 or 4")
			}
			ctx := cmd.Context()
			in, err := Collect(ctx)
			if err != nil {
				if app.Opts.JSON {
					_ = ui.JSON(map[string]string{"error": err.Error()})
				} else {
					ui.Finding(ui.Bad, "Cannot read GPU state: %v", err)
					ui.Hint("gpudx doctor     checks the driver, nvidia-smi and permissions")
				}
				return cli.Exit(2)
			}
			rep := Evaluate(in)
			var diagErr error
			if diag > 0 {
				timeout := dcgm.DiagTimeout(diag)
				if f := cmd.Flag("timeout"); f != nil && f.Changed {
					timeout = 0 // the user's --timeout wins
				}
				rep.Diag, diagErr = runDiag(ctx, diag, force, timeout)
				if diagErr != nil {
					rep.DiagError = diagErr.Error()
				}
			}
			if app.Opts.JSON {
				if err := ui.JSON(rep); err != nil {
					return err
				}
			} else {
				Render(rep)
				if diagErr != nil {
					ui.Println()
					ui.Finding(ui.Bad, "dcgmi diag -r %d did not run: %v", diag, diagErr)
				}
			}
			if rep.Verdict >= ResetGPU || (rep.Diag != nil && rep.Diag.Worst() == ui.Bad) {
				return cli.Exit(2)
			}
			return nil
		},
	}
	cmd.Flags().IntVar(&diag, "diag", 0, "also run DCGM diagnostics at this level (1 quick, 2 medium, 3 long; 2+ need idle GPUs)")
	cmd.Flags().BoolVar(&force, "force", false, "run --diag 2/3 even when processes are using the GPUs")
	return cmd
}

func runDiag(ctx context.Context, level int, force bool, timeout time.Duration) (*dcgm.DiagReport, error) {
	if !dcgm.Installed() {
		return nil, fmt.Errorf("dcgmi is not installed (gpudx setup dcgm)")
	}
	if level >= 2 {
		n, _ := busyGPUs(ctx)
		if n > 0 && !force {
			return nil, fmt.Errorf("%d process(es) are using the GPUs; level %d loads them fully and would disturb or fail that work. Drain the node first, or pass --force", n, level)
		}
		if !app.Opts.JSON {
			ui.Finding(ui.Warn, "Running dcgmi diag -r %d: %s, GPUs at full load. Do not start jobs meanwhile.", level, diagDuration(level))
		}
	}
	return dcgm.Diag(ctx, level, timeout)
}

func diagDuration(level int) string {
	switch level {
	case 2:
		return "takes a few minutes"
	case 3:
		return "takes about 30 minutes"
	case 4:
		return "takes 1-2 hours"
	}
	return "takes seconds"
}

// Render prints the report as findings, the verdict table and next steps.
func Render(r *Report) {
	renderFindings(r)
	ui.Println()
	t := ui.NewTable("GPU", "UUID", "DCGM", "ECC", "ROW REMAP", "XID", "THROTTLE", "NVLINK", "PCIE", "VERDICT")
	for _, g := range r.GPUs {
		row := []string{strconv.Itoa(g.Index), ui.Short(g.UUID)}
		for _, c := range g.Cells() {
			row = append(row, ui.C(c.Level, c.Text))
		}
		row = append(row, ui.C(g.Verdict.Level(), g.Verdict.String()))
		t.Row(row...)
	}
	if len(r.GPUs) > 0 {
		t.Caption(r.GPUs[0].Name + " · " + sourceCaption(r.Sources))
	}
	t.Print()
	if r.Diag != nil {
		RenderDiag(r.Diag)
	}
	renderHints(r)
}

func sourceCaption(ss []Source) string {
	var parts []string
	for _, s := range ss {
		if s.OK {
			parts = append(parts, s.Name+" ✓")
		} else {
			parts = append(parts, s.Name+" ✗")
		}
	}
	return "sources: " + strings.Join(parts, "  ")
}

func renderFindings(r *Report) {
	bad := 0
	for _, g := range r.GPUs {
		if g.Verdict > OK {
			bad++
		}
	}
	if bad == 0 {
		ui.Finding(ui.Good, "All %d GPUs healthy", len(r.GPUs))
	} else {
		// worst first
		order := append([]GPU(nil), r.GPUs...)
		for i := 1; i < len(order); i++ {
			for j := i; j > 0 && order[j].Verdict > order[j-1].Verdict; j-- {
				order[j], order[j-1] = order[j-1], order[j]
			}
		}
		for _, g := range order {
			if g.Verdict == OK {
				continue
			}
			ui.Finding(g.Verdict.Level(), "GPU %d %s %s: %s", g.Index, ui.Dim(ui.Short(g.UUID)),
				ui.C(g.Verdict.Level(), "→ "+g.Verdict.String()), g.Reasons[0])
			for _, more := range g.Reasons[1:] {
				ui.Printf("    %s\n", ui.Dim("also: "+more))
			}
		}
		if ok := len(r.GPUs) - bad; ok > 0 {
			ui.Finding(ui.Good, "%d other GPU(s) healthy", ok)
		}
	}
	for _, n := range r.Notes {
		ui.Finding(ui.Info, "%s", n)
	}
	for _, s := range r.Sources {
		if !s.OK {
			ui.Printf("  %s\n", ui.Dim(fmt.Sprintf("not checked: %s (%s)", s.Name, s.Detail)))
		}
	}
}

func renderHints(r *Report) {
	worst := map[Verdict][]int{}
	for _, g := range r.GPUs {
		worst[g.Verdict] = append(worst[g.Verdict], g.Index)
	}
	if ids := worst[RMA]; len(ids) > 0 {
		ui.Hint("RMA GPU %s: drain it and open a case with the serial number (nvidia-smi -q -i %d | grep -i serial)", ui.Ranks(ids), ids[0])
	}
	if ids := worst[DrainNode]; len(ids) > 0 {
		ui.Hint("drain the node (cordon / take it out of the scheduler), then power-cycle it and re-run gpudx health")
	}
	if ids := worst[ResetGPU]; len(ids) > 0 {
		var list []string
		for _, i := range ids {
			list = append(list, strconv.Itoa(i))
		}
		ui.Hint("reset GPU %s once nothing runs on it: nvidia-smi -r -i %s (on the host, as root), then re-run gpudx health", ui.Ranks(ids), strings.Join(list, ","))
	}
	if ids := worst[Monitor]; len(ids) > 0 {
		ui.Hint("GPU %s: keep watching; gpudx xid --scan and gpudx health --diag 1 add detail", ui.Ranks(ids))
	}
	for _, s := range r.Sources {
		if !s.OK && s.Name == "dcgm" {
			ui.Hint("gpudx setup dcgm     adds DCGM health watches and diagnostics")
		}
	}
	if r.Diag == nil && r.Verdict >= Monitor {
		ui.Hint("gpudx health --diag 2   active hardware test once the GPUs are idle")
	}
}

// RenderDiag prints a DCGM diagnostic report as a table.
func RenderDiag(d *dcgm.DiagReport) {
	ui.Section(fmt.Sprintf("DCGM diagnostics (level %d)", d.Level))
	w := d.Worst()
	switch w {
	case ui.Good:
		ui.Finding(ui.Good, "All %d diagnostic tests passed", len(d.Tests))
	case ui.Bad:
		var failed []string
		for _, t := range d.Tests {
			if dcgm.StatusLevel(t.Result) == ui.Bad {
				failed = append(failed, t.Name)
			}
		}
		ui.Finding(ui.Bad, "Diagnostics failed: %s", strings.Join(failed, ", "))
	default:
		ui.Finding(w, "Diagnostics finished with warnings")
	}
	t := ui.NewTable("CATEGORY", "TEST", "RESULT", "GPUS", "NOTES")
	for _, x := range d.Tests {
		var gpus []string
		for _, g := range x.GPUs {
			gpus = append(gpus, ui.C(dcgm.StatusLevel(g.Result), fmt.Sprintf("%d:%s", g.GPU, strings.ToLower(g.Result))))
		}
		notes := strings.Join(x.Messages, " ")
		if len(notes) > 70 {
			notes = notes[:69] + "…"
		}
		t.Row(x.Category, x.Name, ui.C(dcgm.StatusLevel(x.Result), x.Result), strings.Join(gpus, " "), notes)
	}
	if v := d.Metadata["DCGM Version"]; v != "" {
		t.Caption("DCGM " + v + " · driver " + d.Metadata["Driver Version Detected"])
	}
	t.Print()
	for _, x := range d.Tests {
		if dcgm.StatusLevel(x.Result) >= ui.Warn {
			for _, m := range x.Messages {
				ui.Printf("  %s %s: %s\n", ui.Icon(dcgm.StatusLevel(x.Result)), x.Name, m)
			}
		}
	}
}
