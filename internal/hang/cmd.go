package hang

import (
	"errors"
	"os"
	"path/filepath"
	"time"

	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/job"
	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/runx"
)

// NewCommand is `gpudx hang`.
func NewCommand() *cobra.Command {
	var in Inputs
	var noLive, stacks, resume, yes bool
	var verifyFor time.Duration
	var pick int
	var out report.Output
	cmd := &cobra.Command{
		Use:     "hang [PATHS...]",
		GroupID: app.GroupAsk,
		Short:   "One verdict for a hung job: culprit, victims, and where the culprit is stuck",
		Long: `hang answers five questions about a hung job:

  Stuck?  stuck or just slow: the last step per rank, how long ago, and the normal cadence
  Who?    the culprit vs the victims: the odd one out across ranks (process state, GPU
          activity, missing rank, endpoint not answering), Flight Recorder, desync report
  Where?  where the culprit is stuck: stopped by a signal, CPU side (data loader, I/O, a
          lock), the GPU (a slow kernel), or the fabric (everyone spinning, nobody missing)
  Sick?   is hardware involved: Xid, ECC, row remapping, DCGM health
  Back?   how to recover: the safe next action, what the NCCL watchdog will do and when,
          which checkpoint a restart resumes from, and how to verify

With no arguments, on a node running the job, everything is discovered: the rank
processes (/proc), their log (by following stdout through pipes and tee), the Flight
Recorder dump location (TORCH_NCCL_DEBUG_INFO_TEMP_FILE), the GPUs (nvidia-smi).

With paths, it analyses files: pickled Flight Recorder dumps (or directories of them)
are recognised automatically, everything else is read as a log. The GPUs on this node
are only used if that job still runs here.

Nothing changes the job unless you ask: --stacks sends SIGUSR1 only to ranks that handle
it (faulthandler), --resume sends SIGCONT to stopped ranks after asking. Nothing is
ever killed.`,
		Example: `  gpudx hang                                   # live: the job running on this node
  gpudx hang --stacks                          # + every rank's Python stack (py-spy or faulthandler)
  gpudx hang --resume                          # SIGCONT stopped ranks (asks first), then verify
  gpudx hang --job 2                           # two jobs on this node: the second (as gpudx job numbers them)
  gpudx hang /tmp/fr_dumps job.log             # files: dumps + logs
  gpudx hang ./dumps job.log --no-live -o hang.md`,
		RunE: func(cmd *cobra.Command, args []string) error {
			ctx := cmd.Context()
			for _, a := range args {
				if isFR(a) {
					in.FRPaths = append(in.FRPaths, a)
				} else {
					in.LogPaths = append(in.LogPaths, a)
				}
			}
			files := len(in.FRPaths) > 0 || len(in.LogPaths) > 0
			if !files && !noLive {
				j, err := job.DiscoverWith(ctx, job.Options{Pick: pick})
				if err != nil {
					if errors.Is(err, job.ErrNoJob) {
						d := report.New("Hang")
						d.Command = "gpudx hang"
						d.Add(&report.Section{ID: "hang", Title: "Hang", Skipped: "no running job on this node (no process has RANK/LOCAL_RANK in its environment); for a finished job pass its files: gpudx hang DUMPS LOG"})
						return report.Emit(d, out)
					}
					return err
				}
				in = LiveInputs(j, in)
			} else {
				in.Live = !noLive && runx.Has("nvidia-smi")
			}
			rep, err := Build(ctx, in)
			if err != nil {
				return err
			}
			var extra []*report.Section
			var acts []report.Action
			if stacks || resume {
				if rep.Job == nil {
					return errors.New("--stacks and --resume need a running job on this node (run gpudx hang without files)")
				}
			}
			if stacks {
				s, a := Stacks(ctx, rep)
				extra, acts = append(extra, s), append(acts, a...)
				if len(rep.QA) > 2 {
					rep.QA[2] = qWhere(rep) // now with the culprit's stack
				}
			}
			if resume {
				acts = append(acts, Resume(ctx, rep, ResumeOptions{Yes: yes, Verify: verifyFor})...)
			}
			d := Doc(rep)
			d.Add(extra...)
			d.Actions = append(d.Actions, acts...)
			return report.Emit(d, out)
		},
	}
	f := cmd.Flags()
	f.StringSliceVar(&in.FRPaths, "fr", nil, "Flight Recorder dump files or directories")
	f.StringSliceVar(&in.LogPaths, "logs", nil, "torchrun/NCCL log files, directories or globs")
	f.StringVarP(&in.Prefix, "prefix", "p", "", "Flight Recorder file prefix (default: inferred)")
	f.BoolVar(&noLive, "no-live", false, "don't look at this node (no processes, no GPU state)")
	f.BoolVar(&in.NoHealth, "no-health", false, "live: skip the hardware health check (Sick?)")
	f.BoolVar(&stacks, "stacks", false, "live: get every rank's Python stack (py-spy, else SIGUSR1 where a faulthandler is installed)")
	f.BoolVar(&resume, "resume", false, "live: send SIGCONT to stopped ranks (asks first), then verify that steps resume")
	f.BoolVar(&yes, "yes", false, "with --resume: don't ask")
	f.DurationVar(&verifyFor, "verify", 2*time.Minute, "with --resume: how long to watch for progress")
	job.AddJobFlag(cmd, &pick)
	out.AddFlags(cmd)
	return cmd
}

// isFR reports whether a path is a pickled dump, or a directory containing one.
func isFR(p string) bool {
	st, err := os.Stat(p)
	if err != nil {
		return false
	}
	if !st.IsDir() {
		return isPickle(p)
	}
	ents, _ := os.ReadDir(p)
	for _, e := range ents {
		if !e.IsDir() && isPickle(filepath.Join(p, e.Name())) {
			return true
		}
	}
	return false
}

func isPickle(p string) bool {
	f, err := os.Open(p)
	if err != nil {
		return false
	}
	defer f.Close()
	b := make([]byte, 2)
	if n, _ := f.Read(b); n < 2 {
		return false
	}
	return b[0] == 0x80 && b[1] >= 2 && b[1] <= 5 // pickle protocol 2..5
}
