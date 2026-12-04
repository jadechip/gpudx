package logs

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/cli"
	"github.com/jadechip/gpudx/internal/ui"
)

// NewCommand returns `gpudx logs` and its subcommands.
func NewCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "logs",
		Short: "Search torchrun/NCCL/PyTorch logs and turn them into an incident timeline",
		Long: `Read torchrun, NCCL and PyTorch logs (files, directories, globs, .gz, or stdin) and
answer: what happened when, which rank is the culprit, what did torchrun do about it,
and how does NCCL move data. Lines from many ranks may be interleaved or even glued
together; gpudx splits them and recognises "[rank0]:", "[rank 1]", "[Rank 0]" and NCCL
"host:pid:tid [dev]" prefixes.`,
		Example: `  gpudx logs timeline job.log
  gpudx logs search -p timeout -p culprit logs/
  gpudx logs search --rank 1 -C 2 "step 2[0-9]0" job.log
  gpudx logs transport job.log`,
		GroupID: app.GroupJob,
	}
	cmd.AddCommand(newSearch(), newPresets(), newTimeline(), newRanks(), newTransport())
	return cmd
}

func readInputs(paths []string) ([]*Log, error) {
	if len(paths) == 0 && StdinPiped() {
		return Read(nil, os.Stdin)
	}
	return Read(paths, nil)
}

func parseRankFlag(s string) (map[int]bool, error) {
	if s == "" {
		return nil, nil
	}
	out := map[int]bool{}
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		lo, hi, isRange := strings.Cut(part, "-")
		a, err := strconv.Atoi(strings.TrimSpace(lo))
		if err != nil || a < 0 {
			return nil, fmt.Errorf("bad --rank %q (want e.g. 0,2-5)", part)
		}
		b := a
		if isRange {
			if b, err = strconv.Atoi(strings.TrimSpace(hi)); err != nil || b < a || b-a > 1_000_000 {
				return nil, fmt.Errorf("bad --rank range %q", part)
			}
		}
		for r := a; r <= b; r++ {
			out[r] = true
		}
	}
	return out, nil
}

func looksLikePath(s string) bool {
	if strings.ContainsAny(s, "*?[") {
		m, _ := filepath.Glob(s)
		return len(m) > 0
	}
	_, err := os.Stat(s)
	return err == nil
}

func newSearch() *cobra.Command {
	var (
		fixed, icase, count bool
		presets             []string
		pattern             string
		before, after, ctx  int
		rankS               string
		maxCount            int
	)
	cmd := &cobra.Command{
		Use:     "search [PATTERN] [PATHS...]",
		Aliases: []string{"grep"},
		Short:   "grep for job logs: rank-aware, with presets for common questions",
		Long: `Search logs with an RE2 regular expression and/or presets (see gpudx logs presets).
Output shows file:line, the log timestamp, a rank badge in a stable colour per rank,
and the matching text highlighted. With presets the PATTERN can be omitted.
Exit status is 1 when nothing matches (like grep).`,
		Example: `  gpudx logs search -p timeout -p culprit job.log
  gpudx logs search --rank 1 -A 3 FAULT logs/
  gpudx logs grep -i "connection refused" 'logs/*.log'
  gpudx logs search --count -p errors logs/
  kubectl logs job/train | gpudx logs search -p restarts`,
		Args: cobra.ArbitraryArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			paths := args
			if pattern == "" {
				if len(presets) == 0 || (len(args) > 0 && !looksLikePath(args[0])) {
					if len(args) == 0 {
						return fmt.Errorf("give a PATTERN or -p PRESET (see gpudx logs presets)")
					}
					pattern, paths = args[0], args[1:]
				}
			}
			re, err := BuildPattern(pattern, fixed, icase, presets)
			if err != nil {
				return err
			}
			ranks, err := parseRankFlag(rankS)
			if err != nil {
				return err
			}
			if ctx > 0 {
				before, after = max(before, ctx), max(after, ctx)
			}
			logs, err := readInputs(paths)
			if err != nil {
				return err
			}
			o := SearchOpts{Re: re, Before: before, After: after, Ranks: ranks, MaxCount: maxCount}
			hits := Search(logs, o)
			n := 0
			for _, h := range hits {
				n += len(h.Matches)
			}
			switch {
			case app.Opts.JSON && count:
				err = ui.JSON(Counts(hits))
			case app.Opts.JSON:
				err = ui.JSON(MatchesJSON(hits))
			case count:
				RenderCounts(Counts(hits), re)
			default:
				RenderMatches(hits, o)
				if n > 0 && len(logs) > 0 && ui.IsTTY() {
					files := 0
					for _, h := range hits {
						if len(h.Matches) > 0 {
							files++
						}
					}
					fmt.Fprintln(os.Stderr, ui.Dim(fmt.Sprintf("%d matching line%s in %d file%s", n, plural(n), files, plural(files))))
				}
			}
			if err != nil {
				return err
			}
			if n == 0 {
				if !app.Opts.JSON && !count {
					fmt.Fprintln(os.Stderr, ui.Dim("no matches"))
				}
				return cli.Exit(1)
			}
			return nil
		},
	}
	f := cmd.Flags()
	f.StringVarP(&pattern, "regexp", "e", "", "the PATTERN (use when it starts with - or looks like a file)")
	f.BoolVarP(&fixed, "fixed-strings", "F", false, "treat PATTERN as a literal string, not a regex")
	f.BoolVarP(&icase, "ignore-case", "i", false, "case-insensitive match")
	f.StringSliceVarP(&presets, "preset", "p", nil, "add a preset pattern (repeatable): "+presetNames())
	f.IntVarP(&after, "after-context", "A", 0, "lines of context after each match")
	f.IntVarP(&before, "before-context", "B", 0, "lines of context before each match")
	f.IntVarP(&ctx, "context", "C", 0, "lines of context before and after")
	f.StringVar(&rankS, "rank", "", "only lines from these ranks, e.g. 1 or 0,4-7")
	f.BoolVarP(&count, "count", "c", false, "print a table of match counts per file and rank instead of lines")
	f.IntVarP(&maxCount, "max-count", "m", 0, "stop after N matches per file")
	return cmd
}

func newPresets() *cobra.Command {
	return &cobra.Command{
		Use:   "presets",
		Short: "List the search presets, their regex and what they find",
		Example: `  gpudx logs presets
  gpudx logs search -p stale-signal job.log`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			if app.Opts.JSON {
				return ui.JSON(Presets)
			}
			w := 0
			for _, p := range Presets {
				w = max(w, len(p.Name))
			}
			for _, p := range Presets {
				ui.Println(ui.Accent(p.Name) + strings.Repeat(" ", w-len(p.Name)+2) + p.Meaning)
				ui.Println(strings.Repeat(" ", w+2) + ui.Dim(p.Regex))
			}
			ui.Println()
			ui.Hint("combine presets with -p a -p b (or -p a,b) and add your own PATTERN: gpudx logs search -p timeout -p culprit job.log")
			return nil
		},
	}
}

func newTimeline() *cobra.Command {
	var (
		rankS   string
		attempt int
		full    bool
	)
	cmd := &cobra.Command{
		Use:   "timeline [PATHS...]",
		Short: "Incident timeline: fault, timeout, culprit, dumps, exits, restarts, outcome",
		Long: `Build an incident timeline from job logs: the first fault or error, the NCCL watchdog
timeout (collective, size, how long it ran), the desync report naming the culprit,
Flight Recorder dump signals, process exits with signal names, torchrun restarts,
NCCL init failures, checkpoint resumes, heartbeat-monitor kills and the final verdict.
Events reported by many ranks share one row. Findings follow: the culprit versus the
rank torchrun blamed, how long the hang lasted, what each restart achieved, steps
lost, and known failure patterns such as the stale dump signal after restarts.
Logs whose times overlap are treated as one run; others are reported separately.`,
		Example: `  gpudx logs timeline job.log
  gpudx logs timeline rank0.log rank1.log
  gpudx logs timeline --attempt 2 --full job.log
  gpudx logs timeline --json job.log | jq '.runs[0].findings'`,
		Args: cobra.ArbitraryArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			ranks, err := parseRankFlag(rankS)
			if err != nil {
				return err
			}
			logs, err := readInputs(args)
			if err != nil {
				return err
			}
			inc := Analyze(logs)
			if app.Opts.JSON {
				return ui.JSON(inc)
			}
			RenderIncident(inc, TimelineOpts{Ranks: ranks, Attempt: attempt, Full: full})
			return nil
		},
	}
	f := cmd.Flags()
	f.StringVar(&rankS, "rank", "", "only events from these ranks (job-level events are kept)")
	f.IntVar(&attempt, "attempt", -1, "only this restart attempt (0 = first run)")
	f.BoolVar(&full, "full", false, "do not shorten long details")
	return cmd
}

func newRanks() *cobra.Command {
	return &cobra.Command{
		Use:   "ranks [PATHS...]",
		Short: "Which node, GPU and PCI bus each rank ran on, per restart attempt",
		Long: `Map ranks to nodes, CUDA devices, PCI bus ids and PIDs using NCCL's communicator init
lines (NCCL_DEBUG=INFO), plus pod and GPU UUID when the application logs them. Flags
two ranks sharing a GPU and ranks that moved between attempts. The bus id matches
nvidia-smi, so you can find the physical GPU of a culprit rank.`,
		Example: `  gpudx logs ranks job.log
  gpudx logs ranks --json logs/ | jq '.[0].placements'`,
		Args: cobra.ArbitraryArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			logs, err := readInputs(args)
			if err != nil {
				return err
			}
			inc := Analyze(logs)
			var reps []*RanksReport
			for _, run := range inc.Runs {
				reps = append(reps, Placements(run.Identities))
			}
			if app.Opts.JSON {
				return ui.JSON(reps)
			}
			for i, run := range inc.Runs {
				if len(inc.Runs) > 1 {
					if i > 0 {
						ui.Println()
					}
					ui.Println(ui.Accent(fmt.Sprintf("Run %d", i+1)) + ui.Dim(" · "+strings.Join(run.Files, ", ")))
				}
				RenderRanks(reps[i])
			}
			return nil
		},
	}
}

func newTransport() *cobra.Command {
	return &cobra.Command{
		Use:   "transport [PATHS...]",
		Short: "How NCCL moves data between ranks: P2P/NVLink, SHM, TCP sockets or RDMA",
		Long: `Summarise NCCL "Channel NN : a[x] -> b[y] via TRANSPORT" lines (needs NCCL_DEBUG=INFO) per
rank pair, explain each transport in plain words, and warn about slow fallbacks such
as TCP sockets between GPUs on the same host. A silent fallback looks like "100% GPU
utilisation but slow": this is where you see it.`,
		Example: `  gpudx logs transport job.log
  gpudx logs transport --json logs/`,
		Args: cobra.ArbitraryArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			logs, err := readInputs(args)
			if err != nil {
				return err
			}
			inc := Analyze(logs)
			if app.Opts.JSON {
				var reps []*TransportReport
				for _, run := range inc.Runs {
					reps = append(reps, run.Transport)
				}
				return ui.JSON(reps)
			}
			for i, run := range inc.Runs {
				if len(inc.Runs) > 1 {
					if i > 0 {
						ui.Println()
					}
					ui.Println(ui.Accent(fmt.Sprintf("Run %d", i+1)) + ui.Dim(" · "+strings.Join(run.Files, ", ")))
				}
				RenderTransport(run.Transport)
			}
			return nil
		},
	}
}
