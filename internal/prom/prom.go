// Package prom is a small Prometheus HTTP API client (stdlib only): instant queries,
// range queries, raw samples and label values. Every request goes through runx.HTTPGet,
// so it is traced with -v, recorded with GPUDX_RECORD and replayed with GPUDX_FIXTURES.
//
//	c, err := prom.Discover(ctx, flagURL) // --prom, $GPUDX_PROMETHEUS, else 127.0.0.1:9090
//	if err != nil { section.Skipped = err.Error() }
//	ss, _ := c.Raw(ctx, `DCGM_FI_DEV_GPU_UTIL`, from, to)
package prom

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/url"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/runx"
)

// DefaultURL is tried when neither --prom nor $GPUDX_PROMETHEUS is set.
const DefaultURL = "http://127.0.0.1:9090"

// EnvURL names the environment variable that points gpudx at Prometheus.
const EnvURL = "GPUDX_PROMETHEUS"

// Client talks to one Prometheus server.
type Client struct {
	URL string // base URL, e.g. http://127.0.0.1:9090
}

// Sample is one value at one time.
type Sample struct {
	T time.Time `json:"t"`
	V float64   `json:"v"`
}

// Series is one labelled time series.
type Series struct {
	Labels  map[string]string `json:"labels"`
	Samples []Sample          `json:"samples"`
}

// Name is the series' metric name.
func (s Series) Name() string { return s.Labels["__name__"] }

// Last returns the newest sample (zero Sample if none).
func (s Series) Last() Sample {
	if len(s.Samples) == 0 {
		return Sample{V: math.NaN()}
	}
	return s.Samples[len(s.Samples)-1]
}

// Values returns just the sample values.
func (s Series) Values() []float64 {
	out := make([]float64, len(s.Samples))
	for i, x := range s.Samples {
		out[i] = x.V
	}
	return out
}

// Discover returns a client for the first Prometheus that answers: flagURL, then
// $GPUDX_PROMETHEUS, then DefaultURL (with a short timeout, since it is only a guess).
// The error explains, in a few words, why there is none; callers put it in Skipped.
func Discover(ctx context.Context, flagURL string) (*Client, error) {
	u, how := flagURL, "--prom"
	if u == "" {
		u, how = os.Getenv(EnvURL), "$"+EnvURL
	}
	guess := u == ""
	if guess {
		u, how = DefaultURL, "default"
	}
	if !strings.Contains(u, "://") {
		u = "http://" + u
	}
	c := &Client{URL: strings.TrimRight(u, "/")}
	pctx := ctx
	if guess {
		var cancel context.CancelFunc
		pctx, cancel = context.WithTimeout(ctx, 1500*time.Millisecond)
		defer cancel()
	}
	body, status, err := runx.HTTPGet(pctx, c.URL+"/api/v1/status/buildinfo")
	switch {
	case err != nil && guess:
		return nil, fmt.Errorf("no Prometheus at %s (pass --prom URL or set %s)", c.URL, EnvURL)
	case err != nil:
		return nil, fmt.Errorf("Prometheus at %s (%s) is not reachable: %v", c.URL, how, err)
	case status != 200:
		return nil, fmt.Errorf("%s does not look like Prometheus (HTTP %d on /api/v1/status/buildinfo)", c.URL, status)
	}
	var r apiResponse
	if json.Unmarshal(body, &r) != nil || r.Status != "success" {
		return nil, fmt.Errorf("%s does not look like Prometheus (unexpected answer on /api/v1/status/buildinfo)", c.URL)
	}
	return c, nil
}

type apiResponse struct {
	Status    string          `json:"status"`
	Data      json.RawMessage `json:"data"`
	ErrorType string          `json:"errorType"`
	Error     string          `json:"error"`
}

type queryData struct {
	ResultType string            `json:"resultType"`
	Result     []json.RawMessage `json:"result"`
}

type rawSeries struct {
	Metric map[string]string `json:"metric"`
	Value  []any             `json:"value"`
	Values [][]any           `json:"values"`
}

// Ts formats a time the way the API wants it (Unix seconds, millisecond precision).
// Callers must pass deterministic times for replay to find the same fixture.
func Ts(t time.Time) string {
	return strconv.FormatFloat(float64(t.UnixMilli())/1000, 'f', -1, 64)
}

func (c *Client) get(ctx context.Context, path string, params url.Values) (json.RawMessage, error) {
	u := c.URL + path
	if len(params) > 0 {
		u += "?" + params.Encode()
	}
	body, status, err := runx.HTTPGet(ctx, u)
	if err != nil {
		return nil, err
	}
	var r apiResponse
	if jerr := json.Unmarshal(body, &r); jerr != nil {
		if status != 200 {
			return nil, fmt.Errorf("prometheus: HTTP %d: %s", status, strings.TrimSpace(firstLine(string(body))))
		}
		return nil, fmt.Errorf("prometheus: bad JSON: %v", jerr)
	}
	if r.Status != "success" {
		return nil, fmt.Errorf("prometheus: %s: %s", r.ErrorType, r.Error)
	}
	return r.Data, nil
}

// Query runs an instant query at time at (zero = now). A range selector (`up[5m]`) returns
// the raw samples in that range.
func (c *Client) Query(ctx context.Context, q string, at time.Time) ([]Series, error) {
	p := url.Values{"query": {q}}
	if !at.IsZero() {
		p.Set("time", Ts(at))
	}
	data, err := c.get(ctx, "/api/v1/query", p)
	if err != nil {
		return nil, err
	}
	return parseResult(data)
}

// QueryRange evaluates q every step between start and end.
func (c *Client) QueryRange(ctx context.Context, q string, start, end time.Time, step time.Duration) ([]Series, error) {
	if step <= 0 {
		step = max(time.Second, end.Sub(start)/120)
	}
	p := url.Values{"query": {q}, "start": {Ts(start)}, "end": {Ts(end)}, "step": {strconv.FormatFloat(step.Seconds(), 'f', -1, 64)}}
	data, err := c.get(ctx, "/api/v1/query_range", p)
	if err != nil {
		return nil, err
	}
	return parseResult(data)
}

// Raw returns the samples Prometheus actually scraped for selector in (start, end], with
// no interpolation: the right input for "when did this stop / change".
func (c *Client) Raw(ctx context.Context, selector string, start, end time.Time) ([]Series, error) {
	secs := int64(math.Ceil(end.Sub(start).Seconds()))
	if secs <= 0 {
		return nil, errors.New("prometheus: empty time range")
	}
	return c.Query(ctx, fmt.Sprintf("%s[%ds]", selector, secs), end)
}

// LabelValues lists the values of label (e.g. "__name__" for metric names) seen between
// start and end (zero times = Prometheus' default range).
func (c *Client) LabelValues(ctx context.Context, label string, start, end time.Time) ([]string, error) {
	p := url.Values{}
	if !start.IsZero() {
		p.Set("start", Ts(start))
	}
	if !end.IsZero() {
		p.Set("end", Ts(end))
	}
	data, err := c.get(ctx, "/api/v1/label/"+url.PathEscape(label)+"/values", p)
	if err != nil {
		return nil, err
	}
	var vs []string
	if err := json.Unmarshal(data, &vs); err != nil {
		return nil, fmt.Errorf("prometheus: label values: %v", err)
	}
	sort.Strings(vs)
	return vs, nil
}

func parseResult(data json.RawMessage) ([]Series, error) {
	var qd queryData
	if err := json.Unmarshal(data, &qd); err != nil {
		return nil, fmt.Errorf("prometheus: bad result: %v", err)
	}
	if qd.ResultType == "scalar" || qd.ResultType == "string" {
		var pair []any
		for _, r := range qd.Result {
			var v any
			_ = json.Unmarshal(r, &v)
			pair = append(pair, v)
		}
		if s, ok := sample(pair); ok {
			return []Series{{Labels: map[string]string{}, Samples: []Sample{s}}}, nil
		}
		return nil, nil
	}
	var out []Series
	for _, r := range qd.Result {
		var rs rawSeries
		if err := json.Unmarshal(r, &rs); err != nil {
			return nil, fmt.Errorf("prometheus: bad series: %v", err)
		}
		s := Series{Labels: rs.Metric}
		if s.Labels == nil {
			s.Labels = map[string]string{}
		}
		if rs.Value != nil {
			if x, ok := sample(rs.Value); ok {
				s.Samples = append(s.Samples, x)
			}
		}
		for _, v := range rs.Values {
			if x, ok := sample(v); ok {
				s.Samples = append(s.Samples, x)
			}
		}
		out = append(out, s)
	}
	sort.SliceStable(out, func(i, j int) bool { return labelKey(out[i].Labels) < labelKey(out[j].Labels) })
	return out, nil
}

func sample(pair []any) (Sample, bool) {
	if len(pair) != 2 {
		return Sample{}, false
	}
	ts, ok := pair[0].(float64)
	if !ok {
		return Sample{}, false
	}
	vs, ok := pair[1].(string)
	if !ok {
		return Sample{}, false
	}
	v, err := strconv.ParseFloat(vs, 64)
	if err != nil {
		return Sample{}, false
	}
	sec, frac := math.Modf(ts)
	return Sample{T: time.Unix(int64(sec), int64(math.Round(frac*1000))*int64(time.Millisecond)).UTC(), V: v}, true
}

// labelKey orders series deterministically, numerically where labels are numbers (gpu="10"
// after gpu="9").
func labelKey(l map[string]string) string {
	keys := make([]string, 0, len(l))
	for k := range l {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var b strings.Builder
	for _, k := range keys {
		v := l[k]
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			v = fmt.Sprintf("%012d", n)
		}
		b.WriteString(k + "=" + v + ",")
	}
	return b.String()
}

func firstLine(s string) string {
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return s[:i]
	}
	return s
}

// Rate turns a counter's raw samples into per-second rates between consecutive samples,
// treating a drop as a counter reset (the process restarted). Each output sample is stamped
// with the later of the two times.
func Rate(ss []Sample) []Sample {
	var out []Sample
	for i := 1; i < len(ss); i++ {
		dt := ss[i].T.Sub(ss[i-1].T).Seconds()
		if dt <= 0 {
			continue
		}
		d := ss[i].V - ss[i-1].V
		if d < 0 { // reset: the new process counted from zero
			d = ss[i].V
		}
		out = append(out, Sample{T: ss[i].T, V: d / dt})
	}
	return out
}

// Matches reports whether name matches a shell-style pattern list (e.g. "*_total").
func Matches(name string, patterns ...string) bool {
	for _, p := range patterns {
		switch {
		case strings.HasPrefix(p, "*") && strings.HasSuffix(p, "*") && len(p) > 1:
			if strings.Contains(name, p[1:len(p)-1]) {
				return true
			}
		case strings.HasPrefix(p, "*"):
			if strings.HasSuffix(name, p[1:]) {
				return true
			}
		case strings.HasSuffix(p, "*"):
			if strings.HasPrefix(name, p[:len(p)-1]) {
				return true
			}
		case name == p:
			return true
		}
	}
	return false
}
