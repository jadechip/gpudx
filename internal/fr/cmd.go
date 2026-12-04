package fr

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/ui"
)

// NewCommand returns `gpudx fr`.
func NewCommand() *cobra.Command {
	var (
		prefix string
		view   string
		pgSel  string
		rankS  string
		last   int
	)
	cmd := &cobra.Command{
		Use:   "fr [DIR|FILES...]",
		Short: "Read Flight Recorder dumps: which rank never joined which collective",
		Long: `Read PyTorch Flight Recorder (FR) dumps from every rank and explain a hang.

The culprit is the rank that never joined the first collective the others started
(it is usually quiet: stuck in data loading or host code). The victims are the ranks
waiting inside that collective; they are the ones that time out and get blamed.
Ranks with identical progress are grouped into classes so thousands of ranks stay
readable. Dumps are pickles (or JSON) named <prefix><rank>, e.g. nccl_trace_rank_0;
enable them with TORCH_FR_BUFFER_SIZE=2000 and TORCH_NCCL_DUMP_ON_TIMEOUT=1.

With no arguments, gpudx looks for $TORCH_FR_DUMP_TEMP_FILE<rank> (default
/tmp/nccl_trace_rank_<rank>).`,
		Example: `  gpudx fr /tmp/fr                     # every rank's dump in a directory
  gpudx fr --view grid --last 16 dumps/  # the last 16 collectives, rank by rank
  gpudx fr --view entries --rank 1 dumps/
  gpudx fr --json dumps/ | jq '.process_groups[].culprit'`,
		GroupID: app.GroupJob,
		Args:    cobra.ArbitraryArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			v := View(strings.ToLower(view))
			switch v {
			case ViewAll, ViewVerdict, ViewGrid, ViewClasses, ViewEntries:
			default:
				return fmt.Errorf("--view must be verdict, classes, grid or entries (got %q)", view)
			}
			var ranks []int
			if rankS != "" {
				var err error
				if ranks, err = ParseRanks(rankS); err != nil {
					return err
				}
			}
			paths := args
			if len(paths) == 0 {
				p, pf := defaultLocation()
				paths = []string{p}
				if prefix == "" {
					prefix = pf
				}
			}
			d, err := Load(paths, prefix)
			if err != nil {
				return err
			}
			rep := Analyze(d)
			if pgSel != "" {
				rep = FilterPG(rep, pgSel)
				if len(rep.PGs) == 0 {
					return fmt.Errorf("no process group %q (have: %s)", pgSel, pgNames(Analyze(d)))
				}
			}
			if app.Opts.JSON {
				return ui.JSON(rep)
			}
			Render(d, rep, RenderOpts{View: v, Last: last, Ranks: ranks})
			return nil
		},
	}
	f := cmd.Flags()
	f.StringVarP(&prefix, "prefix", "p", "", "dump file name prefix before the rank number (default: inferred, like torchfrtrace)")
	f.StringVar(&view, "view", "", "show one part only: verdict, classes, grid or entries (default: verdict, classes and grid)")
	f.StringVar(&pgSel, "pg", "", "only this process group (name or description, e.g. 0 or default_pg)")
	f.StringVar(&rankS, "rank", "", "only these ranks in the grid and entries, e.g. 0,3-5")
	f.IntVar(&last, "last", 8, "how many collectives to show in the grid (and entries per rank)")
	return cmd
}

// defaultLocation is where PyTorch writes dumps when TORCH_FR_DUMP_TEMP_FILE is unset.
func defaultLocation() (dir, prefix string) {
	p := os.Getenv("TORCH_FR_DUMP_TEMP_FILE")
	if p == "" {
		p = os.Getenv("TORCH_NCCL_DEBUG_INFO_TEMP_FILE")
	}
	if p == "" {
		p = "/tmp/" + DefaultPrefix
	}
	return filepath.Dir(p), filepath.Base(p)
}

// FilterPG keeps only the process groups whose name or description matches sel.
func FilterPG(rep *Report, sel string) *Report {
	out := *rep
	out.PGs = nil
	out.Findings = nil
	keep := map[string]bool{}
	for _, pg := range rep.PGs {
		if pg.Name == sel || pg.Desc == sel {
			out.PGs = append(out.PGs, pg)
			keep[pg.Name] = true
		}
	}
	for _, f := range rep.Findings {
		if keep[f.PG] {
			out.Findings = append(out.Findings, f)
		}
	}
	return &out
}

func pgNames(rep *Report) string {
	var s []string
	for _, pg := range rep.PGs {
		s = append(s, pg.Label())
	}
	return strings.Join(s, ", ")
}
