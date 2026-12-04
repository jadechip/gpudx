package smi

import (
	"encoding/json"
	"math"
	"regexp"
	"strconv"
	"strings"
)

// Value is a number reported by nvidia-smi. Anything reported as "N/A", "[N/A]",
// "[Not Supported]", missing from the output or otherwise unparsable is NaN, so check
// OK() before trusting it. NaN compares false with everything, which means a threshold
// check on an unknown value simply does not fire. It marshals to JSON null.
type Value float64

// NA is the "not reported" value.
var NA = Value(math.NaN())

// OK reports whether the value was actually reported.
func (v Value) OK() bool { return !math.IsNaN(float64(v)) }

// F returns the value as a float64 (NaN when unknown).
func (v Value) F() float64 { return float64(v) }

// Or returns the value, or def when it is unknown.
func (v Value) Or(def float64) float64 {
	if v.OK() {
		return float64(v)
	}
	return def
}

// MarshalJSON writes null for unknown values.
func (v Value) MarshalJSON() ([]byte, error) {
	if !v.OK() || math.IsInf(float64(v), 0) {
		return []byte("null"), nil
	}
	return json.Marshal(float64(v))
}

// UnmarshalJSON reads null as NA.
func (v *Value) UnmarshalJSON(b []byte) error {
	if string(b) == "null" {
		*v = NA
		return nil
	}
	var f float64
	if err := json.Unmarshal(b, &f); err != nil {
		return err
	}
	*v = Value(f)
	return nil
}

var numRE = regexp.MustCompile(`^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?`)

// ParseValue reads the leading number of an nvidia-smi field such as "58 C",
// "332.58 W", "4268 MiB", "16x" or "100 %". Anything else is NA.
func ParseValue(s string) Value {
	m := numRE.FindString(strings.TrimSpace(s))
	if m == "" {
		return NA
	}
	f, err := strconv.ParseFloat(m, 64)
	if err != nil {
		return NA
	}
	return Value(f)
}

// isNA reports whether s is one of nvidia-smi's "no value" spellings.
func isNA(s string) bool {
	s = strings.Trim(strings.TrimSpace(s), "[]")
	switch strings.ToLower(s) {
	case "", "n/a", "na", "not supported", "not available", "unknown error", "none",
		"requested functionality has been deprecated", "insufficient permissions", "gpu is lost",
		"not found":
		return true
	}
	return false
}

// clean trims s and turns the "no value" spellings into "".
func clean(s string) string {
	s = strings.TrimSpace(s)
	if isNA(s) {
		return ""
	}
	return s
}

func yes(s string) bool { return strings.EqualFold(strings.TrimSpace(s), "yes") }

// ModeOn reports whether an nvidia-smi mode string means "on" ("Enabled", "On").
func ModeOn(s string) bool {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "enabled", "on", "yes":
		return true
	}
	return false
}

// ModeOff reports whether an nvidia-smi mode string means "off" ("Disabled", "Off").
// Unknown or N/A modes are neither on nor off.
func ModeOff(s string) bool {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "disabled", "off", "no":
		return true
	}
	return false
}
