package health

import (
	"context"
	"errors"
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/xid"
)

// Row is one GPU's answer to an nvidia-smi --query-gpu call, keyed by field name.
// Values are trimmed; "[N/A]", "N/A" and "[Not Supported]" are normalised to "".
type Row map[string]string

// Int returns a field as an integer, and false when it is missing or not a number.
func (r Row) Int(field string) (int64, bool) {
	v, err := strconv.ParseInt(strings.TrimSpace(r[field]), 0, 64)
	return v, err == nil
}

// Float returns a field as a float, and false when it is missing or not a number.
func (r Row) Float(field string) (float64, bool) {
	v, err := strconv.ParseFloat(strings.TrimSpace(r[field]), 64)
	return v, err == nil
}

// Yes reports whether a field reads "Yes", "Enabled", "Active" or "1".
func (r Row) Yes(field string) bool {
	switch strings.ToLower(r[field]) {
	case "yes", "enabled", "active", "on", "1", "true":
		return true
	}
	return false
}

// Has reports whether the field has a value (it was queried and is not N/A).
func (r Row) Has(field string) bool { return r[field] != "" }

var invalidField = regexp.MustCompile(`Field "([^"]+)" is not a valid field`)

// ErrNoGPU means nvidia-smi ran but reported no GPU (or could not talk to the driver).
var ErrNoGPU = errors.New("nvidia-smi found no GPU")

// QueryGPU runs `nvidia-smi --query-gpu=<fields> --format=csv,noheader,nounits` and returns
// one Row per GPU. Field names change between drivers, so fields this nvidia-smi does not
// know are dropped and the query retried; the dropped names are returned. Keep each call's
// field list short (about 120 characters) so record/replay fixture names stay unique.
func QueryGPU(ctx context.Context, fields ...string) ([]Row, []string, error) {
	var dropped []string
	for attempt := 0; attempt < 6 && len(fields) > 0; attempt++ {
		res, err := runx.Run(ctx, "nvidia-smi", "--query-gpu="+strings.Join(fields, ","), "--format=csv,noheader,nounits")
		out := res.Stdout + "\n" + res.Stderr
		if m := invalidField.FindStringSubmatch(out); m != nil {
			dropped = append(dropped, m[1])
			fields = without(fields, m[1])
			continue
		}
		if err != nil {
			if strings.Contains(out, "couldn't communicate with the NVIDIA driver") || strings.Contains(out, "No devices were found") {
				return nil, dropped, fmt.Errorf("%w: %s", ErrNoGPU, firstLine(out))
			}
			return nil, dropped, err
		}
		rows := ParseCSV(res.Stdout, fields)
		if len(rows) == 0 {
			return nil, dropped, ErrNoGPU
		}
		return rows, dropped, nil
	}
	return nil, dropped, fmt.Errorf("nvidia-smi rejected every field: %s", strings.Join(dropped, ", "))
}

// ParseCSV parses noheader CSV output from --query-gpu given the queried field names.
func ParseCSV(out string, fields []string) []Row {
	var rows []Row
	for _, line := range strings.Split(out, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		parts := strings.Split(line, ",")
		if len(parts) != len(fields) {
			continue
		}
		r := Row{}
		for i, f := range fields {
			r[f] = clean(parts[i])
		}
		rows = append(rows, r)
	}
	return rows
}

func clean(s string) string {
	s = strings.TrimSpace(s)
	switch strings.ToLower(s) {
	case "[n/a]", "n/a", "[not supported]", "not supported", "[unknown error]", "[insufficient permissions]":
		return ""
	}
	return s
}

func without(fields []string, drop string) []string {
	var out []string
	for _, f := range fields {
		if f != drop {
			out = append(out, f)
		}
	}
	return out
}

func firstLine(s string) string {
	s = strings.TrimSpace(s)
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return s[:i]
	}
	return s
}

// MergeRows merges several queries' rows by the "index" field (every query must include it).
func MergeRows(sets ...[]Row) []Row {
	byIdx := map[string]Row{}
	var order []string
	for _, set := range sets {
		for _, r := range set {
			k := r["index"]
			m, ok := byIdx[k]
			if !ok {
				m = Row{}
				byIdx[k] = m
				order = append(order, k)
			}
			for f, v := range r {
				m[f] = v
			}
		}
	}
	out := make([]Row, 0, len(order))
	for _, k := range order {
		out = append(out, byIdx[k])
	}
	return out
}

// NormalizePCI turns any PCI address spelling into "0000:51:00" (see xid.NormalizePCI).
func NormalizePCI(s string) string { return xid.NormalizePCI(s) }
