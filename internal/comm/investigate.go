package comm

import (
	"context"
	"fmt"
	"strings"

	"github.com/jadechip/gpudx/internal/nccltest"
	"github.com/jadechip/gpudx/internal/report"
)

// Options for Investigate. The zero value runs everything with the quick benchmark.
type Options struct {
	Bench    BenchOptions
	NoBench  bool         // static checks only
	NoTry    bool         // no experiments
	Progress func(string) // optional: called before slow steps (benchmarks)
}

// Investigate answers "why is GPU communication slower than expected?": topology, links,
// P2P, NCCL settings, a benchmark with NCCL's own transport evidence, a preliminary
// comparison with the hardware, and experiments that pin down the cause.
func Investigate(ctx context.Context, o Options) *report.Doc {
	f := newFacts(ctx)
	f.prefetch()
	doc := report.New("GPU communication")
	doc.Command = "gpudx comm"

	var run *BenchRun
	if o.NoBench {
		run = &BenchRun{Skipped: "--no-bench: static checks only"}
		run.Options = o.Bench.Options
	} else {
		run = runBench(f, o.Bench, o.Progress)
	}
	cfg := ncclConfig(f, run)
	diag := diagnose(f, run, cfg, !o.NoTry, o.Progress)

	doc.Add(
		topologySection(f),
		linksSection(f, run.Load),
		p2pSection(f),
		ncclSection(f, run),
		benchSection(run),
		experimentsSection(diag, run),
	)
	doc.Subtitle = subtitle(f, run)
	doc.QA = questions(f, run, cfg, diag)
	doc.Footer = []string{
		"transports: P2P = GPU to GPU (NVLink or PCIe) · SHM = through host shared memory · NET/Socket = TCP · NET/IB = InfiniBand/RoCE (GDRDMA = GPUDirect RDMA)",
		"comparisons with the link bandwidth are preliminary rules of thumb; a job's own step time is the final word",
	}
	return doc
}

func subtitle(f *facts, run *BenchRun) string {
	var parts []string
	if n, err := f.snapshot(); err == nil && len(n.GPUs) > 0 {
		parts = append(parts, fmt.Sprintf("%d× %s", len(n.GPUs), n.GPUs[0].ShortName()), "driver "+n.DriverVersion)
	}
	if run.Ran() {
		parts = append(parts, fmt.Sprintf("%s on %d GPUs", run.Options.Op, run.Options.GPUs))
	}
	return strings.Join(parts, " · ")
}

// staticReference is the reference link when no benchmark ran.
func staticReference(f *facts) (nccltest.Expectation, int) {
	gpus := f.gpus()
	t, _ := f.topology()
	nv, _ := f.nvlinks()
	n := len(gpus)
	if n == 0 && t != nil {
		n = len(t.GPUs())
	}
	return nccltest.ExpectFor(t, gpus, nv, n), n
}

func questions(f *facts, run *BenchRun, cfg NCCLConfig, d *Diagnosis) []report.QA {
	var qa []report.QA
	ref := run.Reference
	n := run.Options.GPUs
	if ref.Desc == "" {
		ref, n = staticReference(f)
	}
	st := situationOf(f, &BenchRun{Options: nccltest.Options{GPUs: n}, NVLinkAll: ref.Fabric == "NVLink"}, cfg)
	refText := ref.Desc
	if ref.LimitGB > 0 {
		refText = fmt.Sprintf("≈%s GB/s (%s)", trimF(ref.LimitGB), ref.Desc)
	}

	// Bottleneck?
	b := report.QA{Q: "Bottleneck?"}
	switch {
	case run.Ran():
		b.A, b.Severity = d.Cause, d.CauseSev
	case run.Skipped != "":
		b.A, b.Severity = "not measured ("+shortSkip(run.Skipped)+"); slowest link "+refText, report.Info
		if k := st.worst; (k == "PHB" || k == "NODE" || k == "SYS") && !st.nvAll {
			b.A += fmt.Sprintf("; the GPUs %s, where NCCL often stages through host memory", pathWords(k))
		}
	default:
		b.A, b.Severity = "the benchmark failed: "+firstLine(run.Error), report.Bad
	}
	qa = append(qa, b)

	// Transport?
	tq := report.QA{Q: "Transport?"}
	if run.Ran() {
		tf := nccltest.TransportFinding(run.Result, run.NVLinkAll)
		t := run.Result.MainTransport()
		tq.A, tq.Severity = orDash(t.Name)+": "+nccltest.Describe(t, run.NVLinkAll), tf.Severity
		if t.Name == "" {
			tq.A = "not logged by NCCL"
		}
		if tf.Severity == report.Info && !isP2P(t) && (st.nvAll || (st.p2pOK != nil && *st.p2pOK)) {
			tq.Severity = report.Warn
		}
	} else {
		tq.A, tq.Severity = "not measured", report.None
	}
	qa = append(qa, tq)

	// Links?
	lq := report.QA{Q: "Links?"}
	if l := st.links; l != nil && len(l.GPUs) > 0 {
		var issues []string
		sev := report.OK
		for _, is := range l.Issues {
			issues = append(issues, is.Text)
			if is.Kind == "nvlink-down" {
				sev = report.Bad
			} else {
				sev = report.Worst(sev, report.Warn)
			}
		}
		if len(issues) > 0 {
			lq.A, lq.Severity = strings.Join(issues, "; "), sev
		} else {
			parts := []string{}
			if same, txt := uniformPCIe(l.GPUs); same {
				p := fmt.Sprintf("PCIe %s on %s", txt, allGPUs(len(l.GPUs)))
				if g := l.GPUs[0]; g.Gen.OK() && g.MaxGen.OK() && g.Gen < g.MaxGen {
					p += " (idle; max Gen" + vint(g.MaxGen) + ")"
				}
				parts = append(parts, p)
			} else {
				parts = append(parts, "PCIe links differ between GPUs (see Links)")
			}
			if l.NVLink {
				g := l.GPUs[0]
				parts = append(parts, fmt.Sprintf("NVLink %d×%s GB/s up, no errors", g.NVActive, trimF(g.NVSpeedGBs)))
			} else {
				parts = append(parts, "no NVLink")
			}
			lq.A, lq.Severity = strings.Join(parts, "; "), report.OK
		}
	} else {
		lq.A = "unknown (nvidia-smi -q -x failed)"
	}
	qa = append(qa, lq)

	// P2P?
	pq := report.QA{Q: "P2P?"}
	switch {
	case st.p2p == nil:
		pq.A = "unknown (nvidia-smi topo -p2p not available)"
	case st.p2pOK != nil && *st.p2pOK:
		pq.A, pq.Severity = fmt.Sprintf("CUDA P2P OK for all %d pairs", st.p2p.Pairs), report.OK
		if run.Ran() {
			if t := run.Result.MainTransport(); isP2P(t) {
				pq.A += "; NCCL uses it"
			} else if t.Name != "" {
				pq.A += "; NCCL didn't use it by default"
				pq.Severity = report.Warn
			}
		}
	default:
		pq.A, pq.Severity = fmt.Sprintf("not between every pair: %s", strings.Join(firstN(st.p2p.NotOK, 3), ", ")), report.Info
	}
	qa = append(qa, pq)

	// Fix?
	fq := report.QA{Q: "Fix?"}
	switch {
	case d.Fix != nil:
		fq.A = fmt.Sprintf("%s → %s faster here (changes the job's settings; validate on your platform)", d.Fix.Cmd, fmtX(d.FixGain))
		fq.Severity = report.Warn
	case run.Ran() && run.Result.Wrong > 0:
		fq.A, fq.Severity = "take the GPUs out of service and check them: gpudx health --diag 2", report.Bad
	case hasIssue(st.links, "pcie-width"):
		fq.A, fq.Severity = "inspect the narrow PCIe link (reseat the GPU, check riser/slot), then rerun gpudx comm", report.Warn
	case hasIssue(st.links, "nvlink-down"):
		fq.A, fq.Severity = "reset the GPUs with NVLinks down (gpudx health), drain the node if they stay down", report.Bad
	case len(d.Planned) > 0:
		fq.A, fq.Severity = "try "+strings.Join(d.Planned, ", ")+" (gpudx comm without --no-try tests it)", report.Info
	case run.Ran() && !d.Off:
		fq.A, fq.Severity = "none needed", report.OK
	case run.Ran():
		fq.A, fq.Severity = "no NCCL setting to change; see the findings", report.Info
	case run.Skipped != "" && len(run.Busy) > 0:
		fq.A = "rerun when the GPUs are idle (or --force) to measure"
	case run.Skipped != "":
		fq.A = "run gpudx comm without --no-bench to measure and test fixes"
		if !strings.HasPrefix(run.Skipped, "--no-bench") {
			fq.A = shortSkip(run.Skipped)
		}
	default:
		fq.A = "see the findings"
	}
	qa = append(qa, fq)
	return qa
}

func hasIssue(l *LinksData, kind string) bool {
	if l == nil {
		return false
	}
	for _, is := range l.Issues {
		if is.Kind == kind {
			return true
		}
	}
	return false
}

func shortSkip(s string) string {
	if i := strings.Index(s, ":"); i > 0 && i < 40 {
		return s[:i]
	}
	if len(s) > 60 {
		return s[:57] + "…"
	}
	return s
}
