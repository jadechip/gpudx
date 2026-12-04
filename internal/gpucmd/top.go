package gpucmd

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"time"

	"github.com/spf13/cobra"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/insight"
	"github.com/jadechip/gpudx/internal/smi"
	"github.com/jadechip/gpudx/internal/ui"
)

// historyLen is how many samples top keeps per GPU (sparklines show the newest ones
// that fit the terminal).
const historyLen = 60

// smoothN is how many recent samples are averaged before classifying activity, so the
// ACTIVITY column does not flicker between steps of a training loop.
const smoothN = 5

// NewTopCommand builds `gpudx top`.
func NewTopCommand() *cobra.Command {
	var interval time.Duration
	var count int
	cmd := &cobra.Command{
		Use:   "top",
		Short: "Live per-GPU utilization, power and activity, with history sparklines",
		Long: `Watch every GPU live: utilization and power bars, sparklines of recent history, and
the ACTIVITY column that tells real compute from spinning. A GPU at 100% util with a
power sparkline near the floor is waiting (typically inside an NCCL collective), not
working; one at 0% while its peers spin is the likely culprit of a hang.

Samples come from 'nvidia-smi --query-gpu' (cheap, safe to leave running). Activity is
classified on the average of the last 5 samples. On a terminal the view redraws in
place (Ctrl-C to quit); when piped, frames are printed one after another.`,
		Example: `  gpudx top
  gpudx top --interval 500ms
  gpudx top --count 5 > top.txt          # five frames, then exit
  gpudx top --json --count 10 | jq -c '.gpus[] | [.index, .activity.activity]'`,
		GroupID: app.GroupGPU,
		Args:    cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			return runTop(cmd.Context(), interval, count)
		},
	}
	cmd.Flags().DurationVarP(&interval, "interval", "i", time.Second, "time between refreshes")
	cmd.Flags().IntVarP(&count, "count", "n", 0, "exit after this many frames (0 = until Ctrl-C)")
	return cmd
}

type gpuHistory struct {
	util, power []float64
}

func (h *gpuHistory) add(u, p float64) {
	h.util = appendCap(h.util, u)
	h.power = appendCap(h.power, p)
}

func appendCap(xs []float64, v float64) []float64 {
	xs = append(xs, v)
	if len(xs) > historyLen {
		xs = xs[len(xs)-historyLen:]
	}
	return xs
}

func tail(xs []float64, n int) []float64 {
	if len(xs) > n {
		return xs[len(xs)-n:]
	}
	return xs
}

func meanOK(xs []float64) float64 {
	s, n := 0.0, 0
	for _, x := range xs {
		if !math.IsNaN(x) {
			s += x
			n++
		}
	}
	if n == 0 {
		return math.NaN()
	}
	return s / float64(n)
}

// TopFrame is one frame of `gpudx top --json` (one JSON object per line).
type TopFrame struct {
	Time     time.Time         `json:"time"`
	GPUs     []TopGPU          `json:"gpus"`
	Findings []insight.Finding `json:"findings"`
}

// TopGPU is one GPU in a TopFrame.
type TopGPU struct {
	smi.Sample
	Procs    int             `json:"procs"`
	Activity insight.Verdict `json:"activity"`
}

func runTop(ctx context.Context, interval time.Duration, count int) error {
	hist := map[int]*gpuHistory{}
	started := false
	return runLive(ctx, interval, count, func(ctx context.Context, frame int) (string, error) {
		ss, err := smi.Poll(ctx)
		if err != nil {
			if !started {
				return "", fail(err)
			}
			return "", err
		}
		started = true
		procs := map[string]int{}
		apps, aerr := smi.ComputeApps(ctx)
		for _, a := range apps {
			procs[a.GPUUUID]++
		}

		fr := TopFrame{Time: time.Now()}
		var rs []insight.Reading
		var vs []insight.Verdict
		for _, s := range ss {
			h := hist[s.Index]
			if h == nil {
				h = &gpuHistory{}
				hist[s.Index] = h
			}
			h.add(s.Util.F(), s.PowerW.F())
			np := -1
			if aerr == nil {
				np = procs[s.UUID]
			}
			r := insight.ReadingOfSample(s, np)
			r.Util, r.PowerW = meanOK(tail(h.util, smoothN)), meanOK(tail(h.power, smoothN))
			v := insight.Classify(r)
			rs, vs = append(rs, r), append(vs, v)
			fr.GPUs = append(fr.GPUs, TopGPU{Sample: s, Procs: np, Activity: v})
		}
		fr.Findings = insight.Peers(rs, vs)

		if app.Opts.JSON {
			b, err := json.Marshal(fr)
			if err != nil {
				return "", err
			}
			return string(b) + "\n", nil
		}
		return capture(func() { renderTop(fr, hist, interval, frame, count) }), nil
	})
}

func renderTop(fr TopFrame, hist map[int]*gpuHistory, interval time.Duration, frame, count int) {
	head := ui.Accent("gpudx top") + dot() + fmt.Sprintf("%d GPU", len(fr.GPUs))
	if len(fr.GPUs) != 1 {
		head += "s"
	}
	head += dot() + "every " + interval.String() + dot() + fr.Time.Format("15:04:05")
	if ui.IsTTY() {
		head += dot() + ui.Dim("Ctrl-C to quit")
	} else if count > 0 {
		head += dot() + ui.Dim(fmt.Sprintf("frame %d/%d", frame, count))
	} else {
		head += dot() + ui.Dim(fmt.Sprintf("frame %d", frame))
	}
	ui.Println(head + replayNote())

	// Fit the sparklines to the terminal: everything else is ~92 columns.
	sparkW := (ui.Width() - 92) / 2
	sparkW = max(8, min(historyLen, sparkW))
	t := ui.NewTable("GPU", "ACTIVITY", "UTIL", "util history", "POWER", "power history", "TEMP", "MEM").AlignRight(0).Compact()
	for _, g := range fr.GPUs {
		h := hist[g.Index]
		lim := g.PowerLimitW.Or(0)
		lvl := g.Activity.Level
		t.Row(
			strconv.Itoa(g.Index),
			activityCell(g.Activity),
			utilCell(g.Util, lvl, 8),
			sparkCell(tail(h.util, sparkW), 100, sparkW, lvl),
			powerCell(g.PowerW, g.PowerLimitW, lvl, 8),
			sparkCell(tail(h.power, sparkW), lim, sparkW, lvl),
			tempCell(g.TempC, smi.NA),
			memCell(g.MemUsedMiB, g.MemTotalMiB),
		)
	}
	t.Caption(fmt.Sprintf("history: last %d samples · spin? = high util at low power (waiting, not computing)", sparkW))
	t.Print()
	printFindings(fr.Findings, 3)
}

// sparkCell renders a fixed-width sparkline (left-padded while history fills up).
func sparkCell(xs []float64, maxV float64, width int, lvl ui.Level) string {
	clean := make([]float64, len(xs))
	for i, x := range xs {
		if math.IsNaN(x) {
			x = 0
		}
		clean[i] = x
	}
	s := ui.Spark(clean, maxV)
	pad := ""
	if n := width - len(clean); n > 0 {
		pad = ui.Dim(repeat("·", n))
	}
	if lvl == ui.Unknown {
		return pad + ui.Dim(s)
	}
	return pad + ui.C(lvl, s)
}

func repeat(s string, n int) string {
	out := ""
	for i := 0; i < n; i++ {
		out += s
	}
	return out
}
