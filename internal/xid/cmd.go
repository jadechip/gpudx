package xid

import (
	"context"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"

	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/cli"
	"github.com/jadechip/gpudx/internal/dcgm"
	"github.com/jadechip/gpudx/internal/ui"
)

// NewCommand returns `gpudx xid`.
func NewCommand() *cobra.Command {
	var scan bool
	cmd := &cobra.Command{
		Use:   "xid [CODE...]",
		Short: "Explain NVIDIA Xid errors, or scan kernel logs for them",
		Long: `Xid errors are the NVIDIA driver's numbered error reports in the kernel log, e.g.

  NVRM: Xid (PCI:0000:57:00): 79, pid=1234, name=python, GPU has fallen off the bus.

With no arguments gpudx lists every Xid it knows, with the likely cause and what to do
(ignore, restart the job, reset the GPU, drain the node, or RMA). Give codes to explain
them. --scan reads the live kernel log (dmesg / journalctl -k / kern.log) or the files you
pass ("-" for stdin), finds Xid lines and summarises them per GPU. If the kernel log is not
readable (common in containers), --scan falls back to DCGM's last-Xid field.

Exit status with --scan: 2 when an Xid needs a GPU reset or worse.`,
		Example: `  gpudx xid                         # the knowledge base as a table
  gpudx xid 79 48                   # what do these mean, and what should I do?
  gpudx xid --scan                  # scan this node's kernel log
  journalctl -k | gpudx xid --scan -   # or any saved dmesg / kern.log files`,
		GroupID: app.GroupHealth,
		RunE: func(cmd *cobra.Command, args []string) error {
			if scan {
				return runScan(cmd.Context(), args)
			}
			if len(args) == 0 {
				return listKB()
			}
			var codes []int
			for _, a := range args {
				n, err := strconv.Atoi(strings.TrimPrefix(strings.ToLower(a), "xid"))
				if err != nil {
					return fmt.Errorf("%q is not an Xid number (try: gpudx xid 79)", a)
				}
				codes = append(codes, n)
			}
			return explain(codes)
		},
	}
	cmd.Flags().BoolVar(&scan, "scan", false, "scan the kernel log (or the given files, - for stdin) for Xid errors")
	return cmd
}

func listKB() error {
	all := All()
	if app.Opts.JSON {
		return ui.JSON(all)
	}
	t := ui.NewTable("XID", "NAME", "LIKELY CAUSE", "SEVERITY", "ACTION").AlignRight(0).Compact()
	for _, e := range all {
		name := e.Name
		if e.Uncertain {
			name += ui.Dim(" (?)")
		}
		t.Row(strconv.Itoa(e.Code), name, strings.Join(e.Causes, ", "), ui.C(e.Severity, e.SeverityWord()), ui.C(e.Action.Level(), e.Action.String()))
	}
	t.Caption("(?) = meaning or action not confirmed for every driver branch; see https://docs.nvidia.com/deploy/xid-errors/")
	t.Print()
	ui.Hint("gpudx xid 79 48     explain specific codes")
	ui.Hint("gpudx xid --scan    find Xids in this node's kernel log")
	return nil
}

func explain(codes []int) error {
	var entries []Entry
	for _, c := range codes {
		entries = append(entries, Get(c))
	}
	if app.Opts.JSON {
		return ui.JSON(entries)
	}
	for i, e := range entries {
		if i > 0 {
			ui.Println()
		}
		printEntry(e)
	}
	return nil
}

func printEntry(e Entry) {
	ui.Printf("%s %s  %s\n", ui.C(e.Severity, fmt.Sprintf("Xid %d", e.Code)), ui.Bold(e.Name),
		ui.Dim("["+e.SeverityWord()+" · ")+ui.C(e.Action.Level(), e.Action.String())+ui.Dim("]"))
	causes := strings.Join(e.Causes, ", ")
	if causes == "" {
		causes = "unknown"
	}
	ui.KV(
		[2]string{"What it means", e.Meaning},
		[2]string{"Likely cause", causes},
		[2]string{"What to do", e.Advice},
	)
	if e.Uncertain {
		ui.Printf("  %s\n", ui.C(ui.Warn, "⚠ not confirmed for every driver branch: check https://docs.nvidia.com/deploy/xid-errors/"))
	}
}

// ScanResult is the --scan output.
type ScanResult struct {
	Sources   []string     `json:"sources"`
	Readable  bool         `json:"kernel_log_readable"`
	Reason    string       `json:"reason,omitempty"`
	Events    []Event      `json:"events"`
	GPUs      []GPUSummary `json:"gpus"`
	DCGMLast  map[int]int  `json:"dcgm_last_xid,omitempty"` // fallback: GPU index -> last Xid (0 = none)
	Worst     Action       `json:"worst_action"`
	GPUsKnown []GPURef     `json:"node_gpus,omitempty"`
}

func runScan(ctx context.Context, files []string) error {
	r := ScanResult{Readable: true}
	if len(files) == 0 {
		text, src, err := ReadKernelLog(ctx)
		if err != nil {
			r.Readable, r.Reason = false, err.Error()
		} else {
			r.Sources = append(r.Sources, src)
			r.Events = append(r.Events, Parse(text, src)...)
		}
	}
	for _, f := range files {
		var b []byte
		var err error
		if f == "-" {
			b, err = io.ReadAll(os.Stdin)
		} else {
			b, err = os.ReadFile(f)
		}
		if err != nil {
			return err
		}
		r.Sources = append(r.Sources, f)
		r.Events = append(r.Events, Parse(string(b), f)...)
	}
	gpus, _ := GPUMap(ctx) // optional: without nvidia-smi we still show PCI addresses
	r.GPUsKnown = gpus
	r.GPUs = Summarize(r.Events, gpus)
	for _, g := range r.GPUs {
		if g.Worst > r.Worst {
			r.Worst = g.Worst
		}
	}
	if !r.Readable {
		if s, err := dcgm.Dmon(ctx, []int{dcgm.FieldXID}, 1); err == nil {
			r.DCGMLast = map[int]int{}
			for _, g := range gpus {
				v, _ := s.GPUValue(g.Index, dcgm.FieldXID)
				n, _ := strconv.Atoi(v)
				r.DCGMLast[g.Index] = n
				if n != 0 {
					if a := ActionFor(n, ""); a > r.Worst {
						r.Worst = a
					}
				}
			}
		}
	}
	if app.Opts.JSON {
		if err := ui.JSON(r); err != nil {
			return err
		}
	} else {
		renderScan(r)
	}
	if r.Worst >= ResetGPU {
		return cli.Exit(2)
	}
	return nil
}

func renderScan(r ScanResult) {
	if !r.Readable && len(r.Sources) == 0 {
		ui.Finding(ui.Warn, "Kernel log not readable here, so Xid lines cannot be scanned")
		ui.Printf("  %s\n", ui.Dim(r.Reason))
		if r.DCGMLast != nil {
			renderDCGMLast(r)
		} else {
			ui.Printf("  %s\n", "DCGM is not available either, so this node's Xids are invisible from here.")
		}
		ui.Hint("run gpudx xid --scan on the host, or pass saved logs: gpudx xid --scan kern.log")
		return
	}
	if len(r.Events) == 0 {
		ui.Finding(ui.Good, "No Xid errors found")
		ui.Printf("  %s\n", ui.Dim("scanned: "+strings.Join(r.Sources, ", ")))
		return
	}
	worst := r.GPUs[0]
	ui.Finding(r.Worst.Level(), "%d Xid error(s) on %d GPU(s); worst: %s needs %s (%s)",
		len(r.Events), len(r.GPUs), gpuLabel(worst), ui.C(worst.Worst.Level(), strings.ToUpper(worst.Worst.String())),
		fmt.Sprintf("Xid %d %s", worst.Codes[0].Code, worst.Codes[0].Name))
	ui.Printf("  %s\n\n", ui.Dim("scanned: "+strings.Join(r.Sources, ", ")))
	t := ui.NewTable("GPU", "UUID", "PCI", "XIDS", "CODES", "LAST SEEN", "ACTION").AlignRight(3)
	for _, g := range r.GPUs {
		last := ""
		for _, c := range g.Codes {
			if c.Last > last {
				last = c.Last
			}
		}
		idx := "?"
		if g.GPU != nil {
			idx = strconv.Itoa(*g.GPU)
		}
		t.Row(idx, ui.Short(g.UUID), g.PCI, strconv.Itoa(g.Total), CodeList(g.Codes), last, ui.C(g.Worst.Level(), g.Worst.String()))
	}
	t.Print()
	// explain each distinct code once, most serious first
	seen := map[int]bool{}
	ui.Println()
	for _, g := range r.GPUs {
		for _, c := range g.Codes {
			if seen[c.Code] {
				continue
			}
			seen[c.Code] = true
			e := Get(c.Code)
			ui.Printf("%s %s: %s\n", ui.C(c.Action.Level(), fmt.Sprintf("Xid %d", c.Code)), ui.Bold(e.Name), e.Meaning)
			ui.Printf("  %s %s\n", ui.Dim("what to do:"), e.Advice)
		}
	}
	for _, g := range r.GPUs {
		if g.GPU == nil {
			ui.Printf("%s\n", ui.Dim(fmt.Sprintf("PCI %s is not a GPU nvidia-smi lists here (log from another node, or the GPU is gone).", g.PCI)))
		}
	}
	ui.Hint("gpudx health      per-GPU verdict combining Xids with ECC, row remapping, NVLink and PCIe")
}

func renderDCGMLast(r ScanResult) {
	ui.Printf("  %s\n", "DCGM's last-Xid field per GPU (it keeps only the most recent one since the host engine started):")
	for _, g := range r.GPUsKnown {
		n := r.DCGMLast[g.Index]
		if n == 0 {
			ui.Printf("    %s GPU %d %s  none\n", ui.Icon(ui.Good), g.Index, ui.Dim(ui.Short(g.UUID)))
			continue
		}
		e := Get(n)
		a := ActionFor(n, "")
		ui.Printf("    %s GPU %d %s  Xid %d %s → %s\n", ui.Icon(a.Level()), g.Index, ui.Dim(ui.Short(g.UUID)), n, e.Name, ui.C(a.Level(), a.String()))
	}
}

func gpuLabel(g GPUSummary) string {
	if g.GPU == nil {
		return "PCI " + g.PCI
	}
	return fmt.Sprintf("GPU %d", *g.GPU)
}

// CodeList renders codes compactly, most serious first: "79, 48×2, 74".
func CodeList(cs []CodeCount) string {
	var parts []string
	for _, c := range cs {
		s := strconv.Itoa(c.Code)
		if c.Count > 1 {
			s += "×" + strconv.Itoa(c.Count)
		}
		parts = append(parts, s)
	}
	return strings.Join(parts, ", ")
}
