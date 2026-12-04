package ui

import (
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"time"
)

// Bar draws a horizontal bar for value in [0,max] using eighth blocks, e.g. "█████▍    ".
// The colour comes from lvl (pass Unknown for no colour).
func Bar(value, maxV float64, width int, lvl Level) string {
	if width <= 0 {
		return ""
	}
	if maxV <= 0 || math.IsNaN(value) {
		return DimS.Render(strings.Repeat("·", width))
	}
	frac := math.Max(0, math.Min(1, value/maxV))
	eighths := int(math.Round(frac * float64(width*8)))
	full, rem := eighths/8, eighths%8
	parts := []string{"", "▏", "▎", "▍", "▌", "▋", "▊", "▉"}
	s := strings.Repeat("█", full)
	if rem > 0 && full < width {
		s += parts[rem]
		full++
	}
	filled := s
	if lvl != Unknown {
		filled = Style(lvl).Render(s)
	}
	return filled + DimS.Render(strings.Repeat("·", width-full))
}

// Spark draws a sparkline "▁▂▄▇" scaled to [0,max] (max<=0 means scale to the data).
func Spark(values []float64, maxV float64) string {
	ticks := []rune("▁▂▃▄▅▆▇█")
	if len(values) == 0 {
		return ""
	}
	if maxV <= 0 {
		for _, v := range values {
			maxV = math.Max(maxV, v)
		}
	}
	var b strings.Builder
	for _, v := range values {
		if maxV <= 0 {
			b.WriteRune(ticks[0])
			continue
		}
		i := int(math.Round(math.Max(0, math.Min(1, v/maxV)) * float64(len(ticks)-1)))
		b.WriteRune(ticks[i])
	}
	return b.String()
}

// Pct formats a 0–100 percentage.
func Pct(v float64) string { return strconv.Itoa(int(math.Round(v))) + "%" }

// Bytes formats a byte count with binary units (KiB, MiB, GiB...).
func Bytes(n float64) string {
	units := []string{"B", "KiB", "MiB", "GiB", "TiB", "PiB"}
	i := 0
	for n >= 1024 && i < len(units)-1 {
		n /= 1024
		i++
	}
	if i == 0 {
		return fmt.Sprintf("%.0f %s", n, units[i])
	}
	return fmt.Sprintf("%.1f %s", n, units[i])
}

// Dur formats a duration compactly: 850ms, 12.3s, 4m05s, 2h10m.
func Dur(d time.Duration) string {
	switch {
	case d < time.Second:
		return fmt.Sprintf("%dms", d.Milliseconds())
	case d < time.Minute:
		return fmt.Sprintf("%.1fs", d.Seconds())
	case d < time.Hour:
		return fmt.Sprintf("%dm%02ds", int(d.Minutes()), int(d.Seconds())%60)
	}
	return fmt.Sprintf("%dh%02dm", int(d.Hours()), int(d.Minutes())%60)
}

// Ranks compresses a set of ranks into "0,2-5,9" (sorted, de-duplicated). Use it whenever
// many ranks share a row: it is what keeps 2,000-rank output readable.
func Ranks(rs []int) string {
	if len(rs) == 0 {
		return "-"
	}
	s := append([]int(nil), rs...)
	sort.Ints(s)
	var out []string
	start, prev := s[0], s[0]
	flush := func() {
		if start == prev {
			out = append(out, strconv.Itoa(start))
		} else {
			out = append(out, fmt.Sprintf("%d-%d", start, prev))
		}
	}
	for _, r := range s[1:] {
		if r == prev {
			continue
		}
		if r == prev+1 {
			prev = r
			continue
		}
		flush()
		start, prev = r, r
	}
	flush()
	return strings.Join(out, ",")
}

// Short shortens long identifiers: a GPU UUID becomes "GPU-6161e0f3".
func Short(uuid string) string {
	if strings.HasPrefix(uuid, "GPU-") && len(uuid) > 12 {
		return uuid[:12]
	}
	if len(uuid) > 16 {
		return uuid[:16] + "…"
	}
	return uuid
}

// Finite is f for JSON, or nil (null) when f is NaN or ±Inf: encoding/json refuses those
// ("unsupported value: NaN"), and gpudx uses NaN for "unknown".
func Finite(f float64) *float64 {
	if math.IsNaN(f) || math.IsInf(f, 0) {
		return nil
	}
	return &f
}

// FiniteNonZero is Finite, and nil for 0 too: for fields where 0 means unknown and is
// omitted (omitempty).
func FiniteNonZero(f float64) *float64 {
	if f == 0 {
		return nil
	}
	return Finite(f)
}

// JSON prints v as indented JSON to ui.Out (for --json).
func JSON(v any) error {
	enc := json.NewEncoder(Out)
	enc.SetEscapeHTML(false) // keep "Driver & GPUs" readable
	enc.SetIndent("", "  ")
	return enc.Encode(v)
}
