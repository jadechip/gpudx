// Package reportcmd is `gpudx report`: every probe, one shareable report.
package reportcmd

import (
	"context"
	"fmt"
	"strings"
	"sync"

	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/doctor"
	"github.com/jadechip/gpudx/internal/health"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/smi"
)

// Options select what goes into the report.
type Options struct {
	Paths []string // logs and Flight Recorder dumps to include (incident, progress)
	Bench bool     // also run an NCCL benchmark (puts load on the GPUs)
}

// NewCommand is `gpudx report`.
func NewCommand() *cobra.Command {
	var o Options
	var out report.Output
	cmd := &cobra.Command{
		Use:     "report [LOGS...]",
		GroupID: app.GroupAsk,
		Short:   "Everything on one page: GPUs, health, links, the running job and findings (md, html, json)",
		Long: `report runs every probe gpudx has and puts the results on one page:

  GPUs        inventory and what each GPU is doing now
  health      per-GPU verdict: DCGM health, ECC, row remapping, Xid, throttling
  links       topology, PCIe and NVLink state, GPU peer-to-peer support
  job         the distributed job running here: ranks, PIDs, GPUs, process state
  incident    restarts, failures and progress from the logs you pass
  readiness   what gpudx doctor would warn about
  bandwidth   NCCL bus bandwidth vs the hardware (only with --bench)

Every finding lists its evidence (command, measured value, expected value) and the next
step; steps that change a job or the node are marked. Write it to a file to share it.`,
		Example: `  gpudx report                        # terminal summary
  gpudx report -o node.html           # one self-contained page to attach to a ticket
  gpudx report -o incident.md job.log # add the incident timeline and progress from job.log
  gpudx report --bench                # also measure NCCL bandwidth (needs idle GPUs)
  gpudx report --json | jq '.sections[].findings[] | select(.severity=="bad")'`,
		RunE: func(cmd *cobra.Command, args []string) error {
			o.Paths = append(o.Paths, args...)
			d := Build(cmd.Context(), o)
			return report.Emit(d, out)
		},
	}
	cmd.Flags().BoolVar(&o.Bench, "bench", false, "also run a short NCCL all_reduce benchmark (puts load on the GPUs)")
	out.AddFlags(cmd)
	return cmd
}

// probe is one step of the report.
type probe struct {
	id  string
	run func(ctx context.Context) *report.Section
}

// Build runs every probe (in parallel) and assembles the report.
func Build(ctx context.Context, o Options) *report.Doc {
	d := report.New("GPU node report")
	d.Command = "gpudx report"
	d.Host = hostname()

	var (
		node  *smi.Node
		hrep  *health.Report
		setup []doctor.Check
	)
	probes := []probe{
		{"gpus", func(ctx context.Context) *report.Section { s, n := ProbeGPUs(ctx); node = n; return s }},
		{"health", func(ctx context.Context) *report.Section { s, r := ProbeHealth(ctx); hrep = r; return s }},
	}
	probes = append(probes, extraProbes(o)...)
	probes = append(probes, probe{"setup", func(ctx context.Context) *report.Section { s, c := ProbeSetup(ctx); setup = c; return s }})

	secs := make([]*report.Section, len(probes))
	var wg sync.WaitGroup
	for i, p := range probes {
		wg.Add(1)
		go func(i int, p probe) {
			defer wg.Done()
			defer func() {
				if r := recover(); r != nil {
					secs[i] = &report.Section{ID: p.id, Title: p.id, Skipped: fmt.Sprintf("probe crashed: %v", r)}
				}
			}()
			secs[i] = p.run(ctx)
		}(i, p)
	}
	wg.Wait()
	d.Add(secs...)

	if node != nil {
		d.Subtitle = fmt.Sprintf("%s · %d× %s · driver %s · CUDA %s", d.Host, len(node.GPUs), modelOf(node), node.DriverVersion, node.CUDAVersion)
	} else {
		d.Subtitle = d.Host
	}
	d.QA = summarize(node, hrep, setup, secs)
	d.Footer = []string{"evidence lines read: measured · expected · interpretation [source @ time]; steps marked \"makes changes\" alter a running job or the node; everything else is read-only"}
	return d
}

// summarize answers the report's questions in one line each.
func summarize(node *smi.Node, h *health.Report, setup []doctor.Check, secs []*report.Section) []report.QA {
	var qa []report.QA
	if h != nil {
		bad := 0
		worst := health.OK
		for _, g := range h.GPUs {
			if g.Verdict > health.OK {
				bad++
			}
			if g.Verdict > worst {
				worst = g.Verdict
			}
		}
		if bad == 0 {
			qa = append(qa, report.QA{Q: "Healthy?", A: fmt.Sprintf("yes: all %d GPUs OK", len(h.GPUs)), Severity: report.OK})
		} else {
			qa = append(qa, report.QA{Q: "Healthy?", A: fmt.Sprintf("no: %d GPU(s) need attention, worst verdict %s", bad, worst), Severity: report.FromLevel(worst.Level())})
		}
	}
	for _, s := range secs {
		if s == nil || s.ID != "links" {
			continue
		}
		for _, q := range s.QA {
			switch q.Q {
			case "Links?":
				qa = append(qa, q)
			case "Bottleneck?":
				if !strings.HasPrefix(q.A, "not measured") {
					qa = append(qa, report.QA{Q: "Comm?", A: q.A, Severity: q.Severity})
				}
			}
		}
	}
	if node != nil {
		procs, busy := 0, 0
		for _, g := range node.GPUs {
			procs += len(g.Processes)
			if g.Util.GPU.OK() && g.Util.GPU.F() > 5 {
				busy++
			}
		}
		switch {
		case procs == 0 && busy == 0:
			qa = append(qa, report.QA{Q: "Busy?", A: fmt.Sprintf("no: %d GPUs idle, no GPU processes", len(node.GPUs)), Severity: report.Info})
		default:
			qa = append(qa, report.QA{Q: "Busy?", A: fmt.Sprintf("%d of %d GPUs busy, %d GPU process(es)", busy, len(node.GPUs), procs), Severity: report.Info})
		}
	}
	for _, s := range secs {
		if s == nil || s.ID != "job" {
			continue
		}
		var job, who *report.QA
		for i, q := range s.QA {
			switch q.Q {
			case "Job?":
				job = &s.QA[i]
			case "Who?":
				who = &s.QA[i]
			}
		}
		switch {
		case who != nil && who.Severity == report.Bad: // the hang investigation ran
			qa = append(qa, report.QA{Q: "Job?", A: "hung: " + who.A, Severity: report.Bad})
		case job != nil:
			qa = append(qa, *job)
		}
	}
	if setup != nil {
		sum := doctor.Summarize(setup)
		switch {
		case sum.Problems > 0:
			qa = append(qa, report.QA{Q: "Ready?", A: fmt.Sprintf("no: %d problem(s), %d warning(s)", sum.Problems, sum.Warnings), Severity: report.Bad})
		case sum.Warnings > 0:
			qa = append(qa, report.QA{Q: "Ready?", A: fmt.Sprintf("yes, with %d warning(s)", sum.Warnings), Severity: report.Warn})
		default:
			qa = append(qa, report.QA{Q: "Ready?", A: "yes", Severity: report.OK})
		}
	}
	return qa
}
