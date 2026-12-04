// Package cli builds the gpudx root command. Feature packages each export
// NewCommand() *cobra.Command (or several); main passes them all to Run.
package cli

import (
	"fmt"
	"os"
	"time"

	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/ui"
)

const banner = `gpudx: answers for GPU training incidents.

Ask a question:
  gpudx job                 the running job, live: ranks, GPUs, logs, Xids, what changed
  gpudx hang                which rank is stuck, and what are the others waiting for?
  gpudx comm                why is GPU communication slow? PCIe, NVLink, NCCL or network
  gpudx around 07:26 LOG    what happened around a time? logs, restarts, GPU metrics
  gpudx progress LOG        is training progressing? restarts, and from which checkpoint
  gpudx rank 3              everything about one rank: PID, GPU, state, stack, logs
  gpudx report -o r.html    all of it in one shareable report (md, html, json)

New node? gpudx doctor checks it's ready; gpudx status shows every GPU at a glance.
Every command takes --json, and -v shows the raw commands it runs.`

// NewRoot builds the root command with global flags and the given subcommands.
func NewRoot(cmds ...*cobra.Command) *cobra.Command {
	cobra.EnableCommandSorting = false // keep the order main passes: questions first
	root := &cobra.Command{
		Use:           "gpudx",
		Short:         "Debug GPU training jobs: GPUs, fabric, health, logs and hangs",
		Long:          banner,
		SilenceUsage:  true,
		SilenceErrors: true,
		Version:       fmt.Sprintf("%s (commit %s, built %s)", app.Version, app.Commit, app.Date),
		PersistentPreRun: func(cmd *cobra.Command, args []string) {
			ui.Init(app.Opts.NoColor || app.Opts.JSON)
		},
	}
	f := root.PersistentFlags()
	f.BoolVar(&app.Opts.JSON, "json", false, "print machine-readable JSON instead of tables")
	f.BoolVar(&app.Opts.NoColor, "no-color", false, "disable colours (also: NO_COLOR=1, or when piping)")
	f.BoolVarP(&app.Opts.Verbose, "verbose", "v", false, "show the underlying commands gpudx runs")
	f.DurationVar(&app.Opts.Timeout, "timeout", 30*time.Second, "timeout for each external command")

	root.AddGroup(
		&cobra.Group{ID: app.GroupAsk, Title: "Ask a question:"},
		&cobra.Group{ID: app.GroupGPU, Title: "Inspect GPUs:"},
		&cobra.Group{ID: app.GroupJob, Title: "Debug a job (logs, hangs):"},
		&cobra.Group{ID: app.GroupHealth, Title: "Health and fabric:"},
		&cobra.Group{ID: app.GroupSetup, Title: "Set up this node:"},
	)
	for _, c := range cmds {
		if c == nil {
			continue
		}
		if c.GroupID != "" && !root.ContainsGroup(c.GroupID) {
			c.GroupID = ""
		}
		root.AddCommand(c)
	}
	return root
}

// Run builds the root command and executes it, exiting non-zero on error.
func Run(cmds ...*cobra.Command) {
	root := NewRoot(cmds...)
	if err := root.Execute(); err != nil {
		var ec interface{ ExitCode() int }
		code := 1
		if e, ok := err.(interface{ ExitCode() int }); ok {
			ec = e
			code = ec.ExitCode()
		}
		if err.Error() != "" {
			fmt.Fprintln(os.Stderr, ui.C(ui.Bad, "error: ")+err.Error())
		}
		os.Exit(code)
	}
}

// ExitError lets a command exit with a specific code without printing an error, e.g.
// doctor returning 2 when a check fails: return cli.Exit(2).
type ExitError struct{ Code int }

func (e ExitError) Error() string { return "" }
func (e ExitError) ExitCode() int { return e.Code }

// Exit returns an error that makes gpudx exit with code, printing nothing extra.
func Exit(code int) error { return ExitError{Code: code} }
