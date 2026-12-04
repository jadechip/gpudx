// gpudx: answers for GPU training incidents.
package main

import (
	"context"

	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/around"
	"github.com/jadechip/gpudx/internal/cli"
	"github.com/jadechip/gpudx/internal/comm"
	"github.com/jadechip/gpudx/internal/doctor"
	"github.com/jadechip/gpudx/internal/fr"
	"github.com/jadechip/gpudx/internal/gpucmd"
	"github.com/jadechip/gpudx/internal/hang"
	"github.com/jadechip/gpudx/internal/health"
	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/jobview"
	"github.com/jadechip/gpudx/internal/logs"
	"github.com/jadechip/gpudx/internal/nccltest"
	"github.com/jadechip/gpudx/internal/progress"
	"github.com/jadechip/gpudx/internal/reportcmd"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/xid"
)

// liveLogs finds the log files of the job running on this node (by following the ranks'
// stdout), so `around` and `progress` work with no arguments where a job runs.
func liveLogs(ctx context.Context) []string {
	paths, _, _ := liveJob(ctx, 0)
	return paths
}

// liveJob is liveLogs for one of several jobs, with the note that says which one it is.
// Logs need no CPU sample and no endpoint probe.
func liveJob(ctx context.Context, pick int) ([]string, []string, error) {
	j, err := job.DiscoverWith(ctx, job.Options{Pick: pick, CPUSample: -1, NoProbe: true})
	if err != nil {
		return nil, nil, err
	}
	var out []string
	for _, l := range j.Logs {
		out = append(out, runx.LocalPath(l))
	}
	var notes []string
	if j.JobsOnNode > 1 {
		notes = append(notes, job.WhichJob(j))
	}
	return out, notes, nil
}

func main() {
	around.DiscoverLogs = liveLogs
	progress.DiscoverLogs = liveLogs
	progress.LiveJob = liveJob
	job.Overview = jobview.RankOverview
	cmds := []*cobra.Command{
		// Ask a question: investigations composed from the primitives below.
		jobview.NewCommand(),
		hang.NewCommand(),
		comm.NewCommand(),
		around.NewCommand(),
		progress.NewCommand(),
		job.NewRankCommand(),
		reportcmd.NewCommand(),
	}
	cmds = append(cmds, gpucmd.NewCommands()...) // status, top, topo, nvlink, procs
	cmds = append(cmds,
		logs.NewCommand(),
		fr.NewCommand(),
		health.NewCommand(),
		xid.NewCommand(),
		nccltest.NewCommand(),
		doctor.NewCommand(),
		doctor.NewSetupCommand(),
	)
	cli.Run(cmds...)
}
