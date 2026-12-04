package doctor

import (
	"fmt"
	"strings"

	"github.com/charmbracelet/lipgloss"
	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/cli"
	"github.com/jadechip/gpudx/internal/ui"
)

// Summary counts checks by outcome (info counts as ok).
type Summary struct {
	OK       int `json:"ok"`
	Warnings int `json:"warnings"`
	Problems int `json:"problems"`
	Unknown  int `json:"unknown"`
}

// Summarize counts the checks.
func Summarize(cs []Check) Summary {
	var s Summary
	for _, c := range cs {
		switch c.Level {
		case ui.Good, ui.Info:
			s.OK++
		case ui.Warn:
			s.Warnings++
		case ui.Bad:
			s.Problems++
		default:
			s.Unknown++
		}
	}
	return s
}

// MissingComponents lists the setup components failing checks point at, in install order.
func MissingComponents(cs []Check) []string {
	want := map[string]bool{}
	for _, c := range cs {
		if c.Component != "" && c.Level >= ui.Warn {
			want[c.Component] = true
		}
	}
	var out []string
	for _, k := range []string{CompDCGM, CompNCCLTests, CompPySpy} {
		if want[k] {
			out = append(out, k)
		}
	}
	return out
}

// Report is the JSON output of gpudx doctor.
type Report struct {
	Checks  []Check  `json:"checks"`
	Summary Summary  `json:"summary"`
	Missing []string `json:"missing_components,omitempty"`
}

// NewCommand returns `gpudx doctor`.
func NewCommand() *cobra.Command {
	var brief bool
	cmd := &cobra.Command{
		Use:   "doctor",
		Short: "Is this node ready to run and debug GPU jobs? Driver, DCGM, NCCL, permissions",
		Long: `Runs fast, read-only readiness checks and says what is missing, what it costs you and
how to fix it:

  Driver & GPUs            nvidia-smi, driver/CUDA, GPUs, persistence, ECC, MIG, NVLink, fabric manager
  DCGM                     dcgmi, nv-hostengine, health watches, profiling module
  NCCL & benchmarks        NCCL library (system / PyTorch wheel), nccl-tests, CUDA toolkit
  Debuggability            pre-arm env of running PyTorch jobs (Flight Recorder, dump on
                           timeout, desync debug, NCCL_DEBUG), py-spy, ptrace, kernel log
  Container & permissions  container type, CAP_SYS_ADMIN, locked-memory limit, /dev/shm
  Network                  InfiniBand/RoCE devices, GPUDirect RDMA

Most fixes are one command: gpudx setup <component>. Exit status 2 when a check fails.`,
		Example: `  gpudx doctor
  gpudx doctor --brief            # only what needs attention
  gpudx doctor --json | jq '.checks[] | select(.status != "ok")'
  gpudx setup                     # install what doctor found missing`,
		GroupID: app.GroupSetup,
		RunE: func(cmd *cobra.Command, args []string) error {
			cs := Run(cmd.Context())
			rep := Report{Checks: cs, Summary: Summarize(cs), Missing: MissingComponents(cs)}
			if app.Opts.JSON {
				if err := ui.JSON(rep); err != nil {
					return err
				}
			} else {
				Render(rep, !brief)
			}
			if rep.Summary.Problems > 0 {
				return cli.Exit(2)
			}
			return nil
		},
	}
	cmd.Flags().BoolVar(&brief, "brief", false, "show only checks that need attention")
	return cmd
}

// Render prints the doctor report: headline, categories, summary.
func Render(rep Report, showAll bool) {
	s := rep.Summary
	switch {
	case s.Problems > 0:
		ui.Finding(ui.Bad, "Not ready: fix %s first%s", names(rep.Checks, ui.Bad), alsoWarn(s.Warnings))
	case s.Warnings > 0:
		ui.Finding(ui.Warn, "Ready to train, with %d warning(s): %s", s.Warnings, names(rep.Checks, ui.Warn))
	default:
		ui.Finding(ui.Good, "Ready: all %d checks passed", s.OK)
	}
	width := 0
	for _, c := range rep.Checks {
		if w := lipgloss.Width(c.Name); w > width {
			width = w
		}
	}
	for _, cat := range Categories {
		var cs []Check
		for _, c := range rep.Checks {
			if c.Category == cat && (showAll || c.Level >= ui.Warn || c.Level == ui.Unknown) {
				cs = append(cs, c)
			}
		}
		if len(cs) == 0 {
			continue
		}
		ui.Section(cat)
		for _, c := range cs {
			pad := strings.Repeat(" ", width-lipgloss.Width(c.Name))
			detail := c.Detail
			if c.Level >= ui.Warn {
				detail = ui.C(c.Level, detail)
			}
			ui.Printf("  %s %s%s  %s\n", ui.Icon(c.Level), c.Name, pad, detail)
			indent := strings.Repeat(" ", width+6)
			if c.Explain != "" && c.Level >= ui.Warn {
				ui.Printf("%s%s\n", indent, ui.Dim(c.Explain))
			}
			if c.Fix != "" && (c.Level >= ui.Warn || c.Level == ui.Info) {
				lines := strings.Split(c.Fix, "\n")
				ui.Printf("%s%s\n", indent, ui.Dim("→ "+lines[0]))
				for _, l := range lines[1:] {
					ui.Printf("%s  %s\n", indent, ui.Dim(l))
				}
			}
		}
	}
	ui.Println()
	parts := []string{
		ui.C(ui.Good, fmt.Sprintf("%d ok", s.OK)),
		ui.C(ui.Warn, fmt.Sprintf("%d warnings", s.Warnings)),
		ui.C(ui.Bad, fmt.Sprintf("%d problems", s.Problems)),
	}
	if s.Unknown > 0 {
		parts = append(parts, ui.Dim(fmt.Sprintf("%d unknown", s.Unknown)))
	}
	ui.Printf("%s %s\n", ui.Bold("Summary:"), strings.Join(parts, ui.Dim(" · ")))
	if len(rep.Missing) > 0 {
		ui.Hint("gpudx setup            installs what is missing: %s (shows the plan first)", strings.Join(rep.Missing, ", "))
	}
}

func alsoWarn(n int) string {
	if n == 0 {
		return ""
	}
	return fmt.Sprintf(" and %d warning(s)", n)
}

func names(cs []Check, l ui.Level) string {
	var out []string
	for _, c := range cs {
		if c.Level == l {
			out = append(out, c.Name)
		}
	}
	return strings.Join(out, ", ")
}
