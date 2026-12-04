// Package app holds process-wide settings shared by every command: global flags and
// build information. It has no dependencies so any package can import it.
package app

import "time"

// Set at build time with -ldflags "-X github.com/jadechip/gpudx/internal/app.Version=...".
var (
	Version = "dev"
	Commit  = "none"
	Date    = "unknown"
)

// Options are the global flags (see internal/cli/root.go).
type Options struct {
	JSON    bool          // --json: machine-readable output instead of tables
	NoColor bool          // --no-color (also honoured: NO_COLOR env var, non-TTY stdout)
	Verbose bool          // -v: show the underlying commands being run
	Timeout time.Duration // --timeout: per external command
}

// Opts is filled in by the root command before any subcommand runs.
var Opts = Options{Timeout: 30 * time.Second}

// Help groups. Set cobra.Command.GroupID to one of these so `gpudx --help` is organised.
const (
	GroupAsk    = "ask"    // hang, comm, around, progress, rank, report: question-driven investigations
	GroupGPU    = "gpu"    // status, top, topo, nvlink, procs
	GroupJob    = "job"    // logs, fr
	GroupHealth = "health" // health, xid, nccl
	GroupSetup  = "setup"  // doctor, setup
)
