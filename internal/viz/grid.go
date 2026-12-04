package viz

import (
	"fmt"
	"math"
	"strings"

	"github.com/jadechip/gpudx/internal/ui"
)

// A GPU card, nvtop-flavoured (31 columns here; cards are 28–32 wide):
//
//	╭─ GPU 2 · A100-PCIE-40GB ────╮
//	│ util ██████████  100%       │
//	│ mem  ███████▊··  31.2/40 GiB│
//	│ pwr  ▁▁▂▂▂▂▂▂▂▂  89/250 W    │
//	│ 64 °C                  spin │
//	│ job 1 · rank 2              │
//	╰─ ⚠ Xid 31 ──────────────────╯
//
// The border and owner line take the job's colour (dim when no job owns the GPU), bars
// and the state word take the state's colour, the bottom border carries the health
// badge, and the selected card has a heavy border and a reversed title.
const (
	cardMinW = 28
	cardMaxW = 32
	cardH    = 7
	cardValW = 11 // "31.2/40 GiB"
)

type boxChars struct{ tl, tr, bl, br, h, v string }

var (
	roundBox = boxChars{"╭", "╮", "╰", "╯", "─", "│"}
	heavyBox = boxChars{"┏", "┓", "┗", "┛", "━", "┃"}
)

func gpuGrid(cards []GPUCard, w int) []string {
	if w <= 0 {
		return nil
	}
	if len(cards) == 0 {
		return []string{fit(ui.Dim("no GPUs"), w)}
	}
	if w < cardMinW {
		return gpuList(cards, w)
	}
	perRow := min(len(cards), (w+1)/(cardMinW+1))
	cw := min(cardMaxW, (w+1)/perRow-1)
	var out []string
	for i := 0; i < len(cards); i += perRow {
		row := cards[i:min(i+perRow, len(cards))]
		boxes := make([][]string, len(row))
		for k, c := range row {
			boxes[k] = card(c, cw)
		}
		for l := 0; l < cardH; l++ {
			parts := make([]string, len(boxes))
			for k := range boxes {
				parts[k] = boxes[k][l]
			}
			out = append(out, fit(strings.Join(parts, " "), w))
		}
	}
	return out
}

// card draws one GPU as cardH lines of exactly w cells.
func card(c GPUCard, w int) []string {
	bx := roundBox
	bst := OwnerStyle(c.OwnerColor)
	if c.Selected {
		bx = heavyBox // not bold: many fonts have no bold box-drawing glyphs
	}
	inner := w - 4 // between "│ " and " │"
	barW := inner - 4 - 1 - 1 - cardValW
	lvl := StateLevel(c.State)
	line := func(content string) string {
		return bst.Render(bx.v) + " " + fit(content, inner) + " " + bst.Render(bx.v)
	}
	label := func(s string) string { return ui.Dim(fmt.Sprintf("%-4s", s)) + " " }

	// title in the top border: "╭─ GPU 2 · A100 ─…─╮"; selected: "┏━" + reversed title
	title := cardTitle(c, w-6)
	top := bst.Render(bx.tl + bx.h)
	if c.Selected {
		top += ui.BoldS.Reverse(true).Render(" " + title + " ")
	} else {
		top += " " + ui.BoldS.Render(title) + " "
	}
	top += bst.Render(strings.Repeat(bx.h, max(0, w-width(top)-1)) + bx.tr)

	util := label("util") + ui.Bar(c.Util, 100, barW, lvl) + " " + pctText(c.Util)
	mem := label("mem") + ui.Bar(c.MemUsed, c.MemTotal, barW, ui.Unknown) + " " + memText(c.MemUsed, c.MemTotal)
	pwr := label("pwr") + powerSpark(c, barW, lvl) + " " + powerText(c.Power, c.PowerLimit)
	temp := "? °C"
	if finite(c.TempC) {
		temp = fmt.Sprintf("%.0f °C", c.TempC)
	}
	state := spread(temp, StateStyle(c.State).Render(c.State.String()), inner)
	owner := ui.Dim("no process")
	if c.Owner != "" {
		owner = OwnerStyle(c.OwnerColor).Render(c.Owner)
	}

	// health badge in the bottom border
	bottom := bst.Render(bx.bl + bx.h)
	if c.Health != "" {
		badge := "⚠ " + c.Health
		st := ui.WarnS
		if c.Bad {
			badge, st = "✗ "+c.Health, ui.BadS
		}
		badge = fit(badge, min(width(badge), w-6))
		bottom += " " + st.Render(badge) + " "
	}
	bottom += bst.Render(strings.Repeat(bx.h, max(0, w-width(bottom)-1)) + bx.br)

	return []string{
		fit(top, w),
		line(util), line(mem), line(pwr), line(state), line(owner),
		fit(bottom, w),
	}
}

// cardTitle is "GPU 2 · A100-PCIE-40GB" in at most n cells (the model is cut first).
func cardTitle(c GPUCard, n int) string {
	gpu := fmt.Sprintf("GPU %d", c.Index)
	if c.Name == "" || width(gpu)+3 >= n {
		return fit(gpu, min(n, width(gpu)))
	}
	name := c.Name
	if room := n - width(gpu) - 3; width(name) > room {
		name = fit(name, room)
	}
	return gpu + " · " + name
}

func pctText(v float64) string {
	if !finite(v) {
		return "?"
	}
	return fmt.Sprintf("%.0f%%", v)
}

// memText is "31.2/40 GiB" (MiB in, GiB out), at most cardValW cells when it can be.
func memText(used, total float64) string {
	const gib = 1024
	switch {
	case !finite(used) && total > 0:
		return fmt.Sprintf("?/%.0f GiB", total/gib)
	case !finite(used):
		return "?"
	case total <= 0 || !finite(total):
		return fmt.Sprintf("%.1f GiB", used/gib)
	}
	s := fmt.Sprintf("%.1f/%.0f GiB", used/gib, total/gib)
	if len(s) > cardValW {
		s = fmt.Sprintf("%.0f/%.0f GiB", used/gib, total/gib)
	}
	return s
}

func powerText(p, limit float64) string {
	switch {
	case !finite(p):
		return "? W"
	case limit > 0 && finite(limit):
		return fmt.Sprintf("%.0f/%.0f W", p, limit)
	}
	return fmt.Sprintf("%.0f W", p)
}

// powerSpark is the recent power draw as a sparkline (newest right) in exactly n cells,
// or a bar of power/limit when there is no history yet.
func powerSpark(c GPUCard, n int, lvl ui.Level) string {
	if n <= 0 {
		return ""
	}
	var hist []float64
	for _, v := range c.History {
		if finite(v) {
			hist = append(hist, math.Max(0, v))
		}
	}
	if len(hist) == 0 {
		return ui.Bar(c.Power, c.PowerLimit, n, lvl)
	}
	if len(hist) > n {
		hist = hist[len(hist)-n:]
	}
	limit := c.PowerLimit
	if !finite(limit) {
		limit = 0
	}
	s := ui.Spark(hist, limit)
	if lvl != ui.Unknown {
		s = ui.Style(lvl).Render(s)
	}
	return padLeft(s, n)
}

// gpuList is the compact form: one line per GPU, for widths too small for a card.
//
//	> GPU 2 ▕██████████▏ 89W spin    job 1·r2  ⚠ Xid 31
func gpuList(cards []GPUCard, w int) []string {
	if w <= 0 {
		return nil
	}
	if len(cards) == 0 {
		return []string{fit(ui.Dim("no GPUs"), w)}
	}
	idxW := 0
	for _, c := range cards {
		idxW = max(idxW, len(fmt.Sprint(c.Index)))
	}
	const barW = 8
	head := 2 + 4 + idxW + 1 // "> GPU 2 "
	withBar := w >= head+barW+2+1+5+8+6
	withPower := w >= head+5+8+4
	out := make([]string, 0, len(cards))
	for _, c := range cards {
		var b strings.Builder
		lvl := StateLevel(c.State)
		if c.Selected {
			b.WriteString(ui.BoldS.Render(">") + " ")
		} else {
			b.WriteString("  ")
		}
		gpu := fmt.Sprintf("GPU %-*d", idxW, c.Index)
		if c.Selected {
			gpu = ui.BoldS.Reverse(true).Render(gpu)
		} else {
			gpu = OwnerStyle(c.OwnerColor).Render(gpu)
		}
		b.WriteString(gpu + " ")
		if withBar {
			b.WriteString(ui.Dim("▕") + ui.Bar(c.Util, 100, barW, lvl) + ui.Dim("▏") + " ")
		}
		if withPower {
			p := "?W"
			if finite(c.Power) {
				p = fmt.Sprintf("%.0fW", c.Power)
			}
			b.WriteString(fmt.Sprintf("%4s ", p))
		}
		b.WriteString(StateStyle(c.State).Render(fmt.Sprintf("%-7s", c.State.String())) + " ")
		if c.Owner != "" {
			b.WriteString(OwnerStyle(c.OwnerColor).Render(shortOwner(c.Owner)))
		}
		if c.Health != "" {
			st, icon := ui.WarnS, "⚠ "
			if c.Bad {
				st, icon = ui.BadS, "✗ "
			}
			b.WriteString("  " + st.Render(icon+c.Health))
		}
		out = append(out, fit(b.String(), w))
	}
	return out
}

// shortOwner squeezes "job 1 · rank 2" into "job 1·r2".
func shortOwner(s string) string {
	s = strings.ReplaceAll(s, " · rank ", "·r")
	return strings.ReplaceAll(s, " · ", "·")
}
