package fr

import (
	"fmt"
	"math"
	"math/big"
	"strconv"
	"strings"

	"github.com/nlpodyssey/gopickle/types"
)

// Some PyTorch versions pickle Flight Recorder entry values as Python repr strings
// ("'nccl:all_reduce'", "[[1049600]]", "True") instead of real ints and lists. The helpers
// here turn both shapes into plain Go values: string, int64, float64, bool, nil, []any,
// map[string]any.

// parsePyLiteral parses a Python literal: 'str', "str", 12, -1.5, 1e3, True, False, None,
// [..], (..), {k: v}. It returns an error for anything else (e.g. a bare word).
func parsePyLiteral(s string) (any, error) {
	p := &pyParser{s: s}
	p.ws()
	v, err := p.value(0)
	if err != nil {
		return nil, err
	}
	p.ws()
	if p.i != len(p.s) {
		return nil, fmt.Errorf("trailing data at %d", p.i)
	}
	return v, nil
}

type pyParser struct {
	s string
	i int
}

func (p *pyParser) ws() {
	for p.i < len(p.s) && (p.s[p.i] == ' ' || p.s[p.i] == '\t' || p.s[p.i] == '\n' || p.s[p.i] == '\r') {
		p.i++
	}
}

func (p *pyParser) value(depth int) (any, error) {
	if depth > 64 {
		return nil, fmt.Errorf("nesting too deep")
	}
	if p.i >= len(p.s) {
		return nil, fmt.Errorf("unexpected end")
	}
	switch c := p.s[p.i]; {
	case c == '\'' || c == '"':
		return p.str()
	case c == '[':
		return p.seq(']', depth)
	case c == '(':
		return p.seq(')', depth)
	case c == '{':
		return p.dict(depth)
	case c == '-' || c == '+' || c == '.' || (c >= '0' && c <= '9'):
		return p.num()
	}
	for _, kw := range []struct {
		w string
		v any
	}{{"True", true}, {"False", false}, {"None", nil}, {"inf", math.Inf(1)}, {"nan", math.NaN()}} {
		if strings.HasPrefix(p.s[p.i:], kw.w) && !identChar(p.s, p.i+len(kw.w)) {
			p.i += len(kw.w)
			return kw.v, nil
		}
	}
	return nil, fmt.Errorf("unexpected %q at %d", p.s[p.i], p.i)
}

func identChar(s string, i int) bool {
	if i >= len(s) {
		return false
	}
	c := s[i]
	return c == '_' || c >= '0' && c <= '9' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z'
}

func (p *pyParser) str() (any, error) {
	q := p.s[p.i]
	p.i++
	var b strings.Builder
	for p.i < len(p.s) {
		c := p.s[p.i]
		switch {
		case c == q:
			p.i++
			return b.String(), nil
		case c == '\\' && p.i+1 < len(p.s):
			p.i++
			switch e := p.s[p.i]; e {
			case 'n':
				b.WriteByte('\n')
			case 't':
				b.WriteByte('\t')
			case 'r':
				b.WriteByte('\r')
			case '0':
				b.WriteByte(0)
			case 'x':
				if p.i+2 < len(p.s) {
					if n, err := strconv.ParseUint(p.s[p.i+1:p.i+3], 16, 8); err == nil {
						b.WriteByte(byte(n))
						p.i += 2
						break
					}
				}
				b.WriteString(`\x`)
			default:
				b.WriteByte(e)
			}
			p.i++
		default:
			b.WriteByte(c)
			p.i++
		}
	}
	return nil, fmt.Errorf("unterminated string")
}

func (p *pyParser) num() (any, error) {
	start := p.i
	for p.i < len(p.s) && strings.IndexByte("+-0123456789.eExXabcdefABCDEF_", p.s[p.i]) >= 0 {
		p.i++
	}
	tok := strings.ReplaceAll(p.s[start:p.i], "_", "")
	if n, err := strconv.ParseInt(tok, 0, 64); err == nil {
		return n, nil
	}
	if f, err := strconv.ParseFloat(tok, 64); err == nil {
		return f, nil
	}
	if bi, ok := new(big.Int).SetString(tok, 0); ok {
		return float64FromBig(bi), nil
	}
	return nil, fmt.Errorf("bad number %q", tok)
}

func (p *pyParser) seq(end byte, depth int) (any, error) {
	p.i++
	out := []any{}
	for {
		p.ws()
		if p.i < len(p.s) && p.s[p.i] == end {
			p.i++
			return out, nil
		}
		v, err := p.value(depth + 1)
		if err != nil {
			return nil, err
		}
		out = append(out, v)
		p.ws()
		if p.i < len(p.s) && p.s[p.i] == ',' {
			p.i++
			continue
		}
		if p.i < len(p.s) && p.s[p.i] == end {
			p.i++
			return out, nil
		}
		return nil, fmt.Errorf("expected , or %c at %d", end, p.i)
	}
}

func (p *pyParser) dict(depth int) (any, error) {
	p.i++
	out := map[string]any{}
	for {
		p.ws()
		if p.i < len(p.s) && p.s[p.i] == '}' {
			p.i++
			return out, nil
		}
		k, err := p.value(depth + 1)
		if err != nil {
			return nil, err
		}
		p.ws()
		if p.i >= len(p.s) || p.s[p.i] != ':' {
			return nil, fmt.Errorf("expected : at %d", p.i)
		}
		p.i++
		p.ws()
		v, err := p.value(depth + 1)
		if err != nil {
			return nil, err
		}
		out[keyString(k)] = v
		p.ws()
		if p.i < len(p.s) && p.s[p.i] == ',' {
			p.i++
			continue
		}
		if p.i < len(p.s) && p.s[p.i] == '}' {
			p.i++
			return out, nil
		}
		return nil, fmt.Errorf("expected , or } at %d", p.i)
	}
}

func float64FromBig(b *big.Int) float64 {
	f, _ := new(big.Float).SetInt(b).Float64()
	return f
}

func keyString(k any) string {
	switch v := k.(type) {
	case string:
		return v
	case nil:
		return "None"
	}
	return fmt.Sprint(k)
}

// norm converts unpickled values (gopickle types) into plain Go values, decoding string
// values that hold a Python repr. Depth-limited so hostile input cannot recurse forever.
func norm(v any, depth int) any {
	if depth > 64 {
		return nil
	}
	switch x := v.(type) {
	case *types.Dict:
		m := make(map[string]any, x.Len())
		for _, e := range *x {
			m[keyString(norm(e.Key, depth+1))] = norm(e.Value, depth+1)
		}
		return m
	case *types.OrderedDict:
		m := make(map[string]any, x.Len())
		for k, e := range x.Map {
			m[keyString(norm(k, depth+1))] = norm(e.Value, depth+1)
		}
		return m
	case *types.List:
		out := make([]any, len(*x))
		for i, e := range *x {
			out[i] = norm(e, depth+1)
		}
		return out
	case *types.Tuple:
		out := make([]any, len(*x))
		for i, e := range *x {
			out[i] = norm(e, depth+1)
		}
		return out
	case []any:
		out := make([]any, len(x))
		for i, e := range x {
			out[i] = norm(e, depth+1)
		}
		return out
	case map[string]any:
		for k, e := range x {
			x[k] = norm(e, depth+1)
		}
		return x
	case int:
		return int64(x)
	case int32:
		return int64(x)
	case uint64:
		return int64(x)
	case float32:
		return float64(x)
	case *big.Int:
		if x.IsInt64() {
			return x.Int64()
		}
		return float64FromBig(x)
	}
	return v
}

// decodeRepr returns the decoded value when s looks like a Python repr ("'abc'", "[1, 2]",
// "True", "756"), otherwise s itself.
func decodeRepr(s string) any {
	t := strings.TrimSpace(s)
	if t == "" {
		return s
	}
	c := t[0]
	looks := c == '\'' || c == '"' || c == '[' || c == '(' || c == '{' || c == '-' || (c >= '0' && c <= '9') ||
		t == "True" || t == "False" || t == "None"
	if !looks {
		return s
	}
	if v, err := parsePyLiteral(t); err == nil {
		return v
	}
	return s
}

// --- typed accessors over normalised maps ---

func getStr(m map[string]any, k string) string {
	switch v := m[k].(type) {
	case string:
		// Repr-encoded strings ("'nccl:all_reduce'") lose their quotes; anything else
		// (including "2.10") is kept verbatim.
		if len(v) >= 2 && (v[0] == '\'' || v[0] == '"') && v[len(v)-1] == v[0] {
			if d, ok := decodeRepr(v).(string); ok {
				return d
			}
		}
		if v == "None" {
			return ""
		}
		return v
	case nil:
		return ""
	case int64:
		return strconv.FormatInt(v, 10)
	case float64:
		return strconv.FormatFloat(v, 'g', -1, 64)
	case bool:
		if v {
			return "True"
		}
		return "False"
	}
	return fmt.Sprint(m[k])
}

func toInt(v any) (int64, bool) {
	switch x := v.(type) {
	case int64:
		return x, true
	case int:
		return int64(x), true
	case float64:
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return 0, false
		}
		return int64(x), true
	case bool:
		if x {
			return 1, true
		}
		return 0, true
	case string:
		if n, err := strconv.ParseInt(strings.TrimSpace(x), 10, 64); err == nil {
			return n, true
		}
		switch d := decodeRepr(x).(type) {
		case string:
			if n, err := strconv.ParseInt(strings.TrimSpace(d), 10, 64); err == nil {
				return n, true
			}
		case nil:
		default:
			return toInt(d)
		}
	}
	return 0, false
}

func getInt(m map[string]any, k string, def int64) int64 {
	if n, ok := toInt(m[k]); ok {
		return n
	}
	return def
}

func getFloat(m map[string]any, k string, def float64) float64 {
	switch x := m[k].(type) {
	case float64:
		return x
	case int64:
		return float64(x)
	case string:
		if f, err := strconv.ParseFloat(strings.Trim(x, "'\" "), 64); err == nil {
			return f
		}
	}
	return def
}

func getBool(m map[string]any, k string) bool {
	switch x := m[k].(type) {
	case bool:
		return x
	case int64:
		return x != 0
	case string:
		return strings.EqualFold(strings.Trim(x, "'\" "), "true")
	}
	return false
}

func toList(v any) []any {
	switch x := v.(type) {
	case []any:
		return x
	case string:
		if d, ok := decodeRepr(x).([]any); ok {
			return d
		}
	}
	return nil
}

func getSizes(m map[string]any, k string) [][]int64 {
	var out [][]int64
	for _, t := range toList(m[k]) {
		var dims []int64
		for _, d := range toList(t) {
			if n, ok := toInt(d); ok {
				dims = append(dims, n)
			}
		}
		if dims == nil {
			dims = []int64{}
		}
		out = append(out, dims)
	}
	return out
}

func getStrList(m map[string]any, k string) []string {
	var out []string
	for _, e := range toList(m[k]) {
		if s, ok := e.(string); ok {
			out = append(out, getStr(map[string]any{"v": s}, "v"))
		} else {
			out = append(out, fmt.Sprint(e))
		}
	}
	return out
}

func getIntList(v any) []int {
	var out []int
	for _, e := range toList(v) {
		if n, ok := toInt(e); ok {
			out = append(out, int(n))
		}
	}
	return out
}

func getMap(m map[string]any, k string) map[string]any {
	switch x := m[k].(type) {
	case map[string]any:
		return x
	case string:
		if d, ok := decodeRepr(x).(map[string]any); ok {
			return d
		}
	}
	return nil
}
