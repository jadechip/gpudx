// Package dcgm wraps the dcgmi command line (DCGM, NVIDIA's Data Center GPU Manager):
// discovery, health watches and checks, active diagnostics and field sampling (dmon).
//
// Every call goes through internal/runx, so it replays from fixtures on a laptop. Errors
// are classified so callers can say what is missing: ErrNotInstalled (no dcgmi),
// ErrHostEngine (dcgmi is there but nv-hostengine is not running or not reachable) and
// ErrModuleNotLoaded (e.g. profiling fields without CAP_SYS_ADMIN).
package dcgm

import (
	"context"
	"errors"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/app"
	"github.com/jadechip/gpudx/internal/runx"
	"github.com/jadechip/gpudx/internal/ui"
)

var (
	// ErrNotInstalled means dcgmi is not on PATH.
	ErrNotInstalled = errors.New("dcgmi is not installed")
	// ErrHostEngine means dcgmi could not connect to nv-hostengine.
	ErrHostEngine = errors.New("cannot reach the DCGM host engine (nv-hostengine)")
	// ErrModuleNotLoaded means the request needs a DCGM module that is not loaded, which in
	// containers usually means missing privileges (profiling needs CAP_SYS_ADMIN).
	ErrModuleNotLoaded = errors.New("DCGM module not loaded")
)

// Common DCGM field IDs used by gpudx.
const (
	FieldPCIeReplay  = 202 // DCGM_FI_DEV_PCIE_REPLAY_COUNTER
	FieldGPUUtil     = 203 // DCGM_FI_DEV_GPU_UTIL
	FieldXID         = 230 // DCGM_FI_DEV_XID_ERRORS (last Xid seen, 0 = none)
	FieldSMActive    = 1002
	FieldTensorActiv = 1004
)

// run runs dcgmi and classifies failures.
func run(ctx context.Context, args ...string) (runx.Result, error) {
	res, err := runx.Run(ctx, "dcgmi", args...)
	return res, classify(res, err)
}

func classify(res runx.Result, err error) error {
	if err == nil {
		return nil
	}
	if errors.Is(err, runx.ErrNotFound) {
		if runx.Replaying() {
			return fmt.Errorf("%w (%v)", ErrNotInstalled, err)
		}
		return ErrNotInstalled
	}
	all := strings.ToLower(res.Stdout + " " + res.Stderr + " " + err.Error())
	switch {
	case strings.Contains(all, "unable to establish a connection"),
		strings.Contains(all, "unable to connect to host engine"),
		strings.Contains(all, "host engine connection invalid"),
		strings.Contains(all, "connection to host engine"):
		return fmt.Errorf("%w: %s", ErrHostEngine, firstLine(res.Stderr+res.Stdout))
	case strings.Contains(all, "not currently loaded"), strings.Contains(all, "result: -33"):
		return fmt.Errorf("%w: %s", ErrModuleNotLoaded, firstLine(res.Stderr+res.Stdout))
	}
	return err
}

// Installed reports whether dcgmi is available.
func Installed() bool { return runx.Has("dcgmi") }

var versionRe = regexp.MustCompile(`(?i)version:?\s*([0-9][0-9.]*)`)

// Version returns the dcgmi version, e.g. "4.8.0".
func Version(ctx context.Context) (string, error) {
	res, err := run(ctx, "--version")
	if err != nil {
		return "", err
	}
	if m := versionRe.FindStringSubmatch(res.Stdout); m != nil {
		return m[1], nil
	}
	return "", fmt.Errorf("could not read version from dcgmi --version")
}

// --- discovery -------------------------------------------------------------------------

// GPU is one GPU as DCGM sees it.
type GPU struct {
	ID       int    `json:"id"`
	Name     string `json:"name"`
	PCIBusID string `json:"pci_bus_id"`
	UUID     string `json:"uuid"`
}

// Discovery is the result of `dcgmi discovery -l`.
type Discovery struct {
	GPUs       []GPU `json:"gpus"`
	NvSwitches int   `json:"nvswitches"`
	ConnectX   int   `json:"connectx"`
}

// Discover runs `dcgmi discovery -l`. Success also proves the host engine is reachable.
func Discover(ctx context.Context) (*Discovery, error) {
	res, err := run(ctx, "discovery", "-l")
	if err != nil {
		return nil, err
	}
	return ParseDiscovery(res.Stdout), nil
}

var countRe = regexp.MustCompile(`^(\d+)\s+(GPUs?|NvSwitch(?:es)?|ConnectX)\s+found`)

// ParseDiscovery parses `dcgmi discovery -l`.
func ParseDiscovery(out string) *Discovery {
	d := &Discovery{}
	section := ""
	for _, line := range strings.Split(out, "\n") {
		t := strings.TrimSpace(line)
		if m := countRe.FindStringSubmatch(t); m != nil {
			n, _ := strconv.Atoi(m[1])
			section = strings.ToLower(m[2])
			switch {
			case strings.HasPrefix(section, "nvswitch"):
				d.NvSwitches = n
			case section == "connectx":
				d.ConnectX = n
			}
			continue
		}
		if !strings.HasPrefix(section, "gpu") {
			continue
		}
		cells := rowCells(t)
		if len(cells) < 2 {
			continue
		}
		if id, err := strconv.Atoi(cells[0]); err == nil {
			d.GPUs = append(d.GPUs, GPU{ID: id})
		}
		if len(d.GPUs) == 0 {
			continue
		}
		g := &d.GPUs[len(d.GPUs)-1]
		k, v, ok := strings.Cut(cells[1], ":")
		if !ok {
			continue
		}
		v = strings.TrimSpace(v)
		switch strings.TrimSpace(k) {
		case "Name":
			g.Name = v
		case "PCI Bus ID":
			g.PCIBusID = v
		case "Device UUID":
			g.UUID = v
		}
	}
	return d
}

// --- health watches ---------------------------------------------------------------------

// Watch is one health-watch system and whether it is enabled.
type Watch struct {
	System string `json:"system"`
	On     bool   `json:"on"`
}

// HealthWatches runs `dcgmi health -f` (which systems are watched).
func HealthWatches(ctx context.Context) ([]Watch, error) {
	res, err := run(ctx, "health", "-f")
	if err != nil {
		return nil, err
	}
	return ParseWatches(res.Stdout), nil
}

// ParseWatches parses `dcgmi health -f`.
func ParseWatches(out string) []Watch {
	var ws []Watch
	for _, line := range strings.Split(out, "\n") {
		c := rowCells(strings.TrimSpace(line))
		if len(c) != 2 {
			continue
		}
		switch strings.ToLower(c[1]) {
		case "on":
			ws = append(ws, Watch{System: c[0], On: true})
		case "off":
			ws = append(ws, Watch{System: c[0], On: false})
		}
	}
	return ws
}

// WatchesOn counts enabled watches.
func WatchesOn(ws []Watch) int {
	n := 0
	for _, w := range ws {
		if w.On {
			n++
		}
	}
	return n
}

// --- health check -----------------------------------------------------------------------

// Incident is one problem DCGM's health check reports for a GPU subsystem.
type Incident struct {
	System  string `json:"system"` // "PCIe", "Memory", "NVLink", "Thermal", ...
	Status  string `json:"status"` // "Warning" / "Failure"
	Message string `json:"message,omitempty"`
}

// GPUHealth is one GPU's health verdict.
type GPUHealth struct {
	ID        int        `json:"id"`
	Status    string     `json:"status"`
	Incidents []Incident `json:"incidents,omitempty"`
}

// HealthReport is the result of `dcgmi health -c`.
type HealthReport struct {
	Overall string      `json:"overall"`
	GPUs    []GPUHealth `json:"gpus,omitempty"`
}

// GPU returns the health of GPU id. DCGM lists only GPUs with incidents, so a GPU missing
// from a report that lists others (or from a "Healthy" report) is healthy; ok=false means
// the report does not say.
func (h *HealthReport) GPU(id int) (GPUHealth, bool) {
	for _, g := range h.GPUs {
		if g.ID == id {
			return g, true
		}
	}
	if len(h.GPUs) > 0 || strings.EqualFold(h.Overall, "Healthy") {
		return GPUHealth{ID: id, Status: "Healthy"}, true
	}
	return GPUHealth{ID: id}, false
}

// HealthCheck runs `dcgmi health -c`. Watches only see what happened after they were
// enabled (`dcgmi health -s a`).
func HealthCheck(ctx context.Context) (*HealthReport, error) {
	res, err := run(ctx, "health", "-c")
	if err != nil && res.Stdout == "" {
		return nil, err
	}
	h := ParseHealth(res.Stdout)
	if h.Overall == "" && err != nil {
		return nil, err
	}
	return h, nil
}

var (
	gpuRowRe      = regexp.MustCompile(`^(?:->\s*|GPU ID:\s*|GPU\s+)(\d+)$`)
	systemRowRe   = regexp.MustCompile(`^(?:->\s*)?(.+?) system$`)
	inlineSystem  = regexp.MustCompile(`^(.+?) system:\s*(\w+)(?:\s*-\s*(.*))?$`)
	categoryRowRe = regexp.MustCompile(`^->\s*(Errors|Warnings|Incidents)$`)
)

// ParseHealth parses `dcgmi health -c` (DCGM 1.x–4.x table layouts).
func ParseHealth(out string) *HealthReport {
	h := &HealthReport{}
	var gpu *GPUHealth
	var inc *Incident
	flushGPU := func() {
		if gpu != nil {
			if inc != nil {
				gpu.Incidents = append(gpu.Incidents, *inc)
				inc = nil
			}
			h.GPUs = append(h.GPUs, *gpu)
			gpu = nil
		}
	}
	for _, line := range strings.Split(out, "\n") {
		c := rowCells(strings.TrimSpace(line))
		if len(c) != 2 {
			continue
		}
		left, right := c[0], c[1]
		switch {
		case strings.HasPrefix(left, "Overall Health"):
			h.Overall = firstWord(right)
		case gpuRowRe.MatchString(left):
			flushGPU()
			id, _ := strconv.Atoi(gpuRowRe.FindStringSubmatch(left)[1])
			gpu = &GPUHealth{ID: id, Status: firstWord(right)}
		case categoryRowRe.MatchString(left), left == "GPU":
		case systemRowRe.MatchString(left) && gpu != nil:
			if inc != nil {
				gpu.Incidents = append(gpu.Incidents, *inc)
			}
			inc = &Incident{System: systemRowRe.FindStringSubmatch(left)[1], Status: firstWord(right)}
		case left == "" && gpu != nil && right != "":
			if m := inlineSystem.FindStringSubmatch(right); m != nil {
				if inc != nil {
					gpu.Incidents = append(gpu.Incidents, *inc)
				}
				inc = &Incident{System: m[1], Status: m[2], Message: m[3]}
				continue
			}
			if inc == nil {
				inc = &Incident{System: "GPU", Status: gpu.Status}
			}
			inc.Message = strings.TrimSpace(inc.Message + " " + right)
		}
	}
	flushGPU()
	return h
}

// StatusLevel maps DCGM words (Healthy/Pass/Warning/Failure/Skip...) to a ui.Level.
func StatusLevel(s string) ui.Level {
	switch strings.ToLower(firstWord(s)) {
	case "healthy", "pass", "passed", "ok":
		return ui.Good
	case "warning", "warn":
		return ui.Warn
	case "failure", "fail", "failed", "error":
		return ui.Bad
	case "skip", "skipped", "not":
		return ui.Info
	}
	return ui.Unknown
}

// --- diagnostics ------------------------------------------------------------------------

// DiagGPU is one GPU's result for one diagnostic test.
type DiagGPU struct {
	GPU    int    `json:"gpu"`
	Result string `json:"result"`
}

// DiagTest is one diagnostic test (e.g. "memory", "pcie", "targeted_stress").
type DiagTest struct {
	Category string    `json:"category"`
	Name     string    `json:"name"`
	Result   string    `json:"result"` // Pass / Fail / Warn / Skip
	GPUs     []DiagGPU `json:"gpus,omitempty"`
	Messages []string  `json:"messages,omitempty"`
}

// DiagReport is the result of `dcgmi diag -r N`.
type DiagReport struct {
	Level    int               `json:"level"`
	Metadata map[string]string `json:"metadata,omitempty"`
	Tests    []DiagTest        `json:"tests"`
}

// Worst returns the worst test result level.
func (d *DiagReport) Worst() ui.Level {
	w := ui.Unknown
	for _, t := range d.Tests {
		w = ui.Worst(w, StatusLevel(t.Result))
	}
	return w
}

// DiagTimeout is a generous upper bound for each run level.
func DiagTimeout(level int) time.Duration {
	switch level {
	case 1:
		return 3 * time.Minute
	case 2:
		return 20 * time.Minute
	case 3:
		return 90 * time.Minute
	}
	return 4 * time.Hour
}

// Diag runs `dcgmi diag -r level`. timeout <= 0 keeps the global --timeout.
func Diag(ctx context.Context, level int, timeout time.Duration) (*DiagReport, error) {
	var res runx.Result
	var err error
	withTimeout(timeout, func() { res, err = run(ctx, "diag", "-r", strconv.Itoa(level)) })
	if res.Stdout == "" && err != nil {
		return nil, err
	}
	d := ParseDiag(res.Stdout)
	d.Level = level
	if len(d.Tests) == 0 && err != nil {
		return nil, err
	}
	return d, nil
}

var (
	sectionRe = regexp.MustCompile(`^\|-+\s+(.+?)\s+-+\+`)
	gpuResRe  = regexp.MustCompile(`^GPU\s?(\d+):\s*(\w+)`)
)

// ParseDiag parses the table printed by `dcgmi diag`.
func ParseDiag(out string) *DiagReport {
	d := &DiagReport{Metadata: map[string]string{}}
	category := ""
	var cur *DiagTest
	flush := func() {
		if cur != nil {
			d.Tests = append(d.Tests, *cur)
			cur = nil
		}
	}
	for _, line := range strings.Split(out, "\n") {
		t := strings.TrimSpace(line)
		if m := sectionRe.FindStringSubmatch(t); m != nil {
			flush()
			category = m[1]
			continue
		}
		c := rowCells(t)
		if len(c) != 2 || c[0] == "Diagnostic" {
			continue
		}
		left, right := c[0], c[1]
		if category == "Metadata" {
			if left != "" {
				d.Metadata[left] = right
			}
			continue
		}
		if category == "" {
			continue
		}
		switch {
		case left != "" && !strings.HasPrefix(strings.ToLower(left), "warning") && !strings.HasPrefix(strings.ToLower(left), "info"):
			flush()
			cur = &DiagTest{Category: category, Name: left, Result: firstWord(right)}
			if rest := strings.TrimSpace(strings.TrimPrefix(right, firstWord(right))); rest != "" && rest != "- All" {
				cur.Messages = append(cur.Messages, strings.TrimLeft(rest, "- "))
			}
		case cur != nil && right != "":
			if m := gpuResRe.FindStringSubmatch(right); m != nil {
				id, _ := strconv.Atoi(m[1])
				cur.GPUs = append(cur.GPUs, DiagGPU{GPU: id, Result: m[2]})
				continue
			}
			msg := right
			if left != "" {
				msg = left + ": " + right
			}
			// wrapped text continues the previous message
			if n := len(cur.Messages); n > 0 && left == "" && !strings.HasPrefix(right, "Warning") && !strings.HasPrefix(right, "Info") {
				cur.Messages[n-1] += " " + right
			} else {
				cur.Messages = append(cur.Messages, msg)
			}
		}
	}
	flush()
	return d
}

// --- dmon -------------------------------------------------------------------------------

// Samples maps an entity ("GPU 0") to field ID to the last value seen ("N/A" kept as "").
type Samples map[string]map[int]string

// Dmon runs `dcgmi dmon -e <fields> -c <count>` and returns the last sample per entity.
func Dmon(ctx context.Context, fields []int, count int) (Samples, error) {
	ids := make([]string, len(fields))
	for i, f := range fields {
		ids[i] = strconv.Itoa(f)
	}
	res, err := run(ctx, "dmon", "-e", strings.Join(ids, ","), "-c", strconv.Itoa(count))
	if err != nil {
		return nil, err
	}
	return ParseDmon(res.Stdout), nil
}

// ParseDmon parses dmon output: a "#Entity <ids...>" header, a units row, then one row
// per entity per sample.
func ParseDmon(out string) Samples {
	s := Samples{}
	var ids []int
	for _, line := range strings.Split(out, "\n") {
		f := strings.Fields(line)
		if len(f) == 0 {
			continue
		}
		if f[0] == "#Entity" {
			ids = ids[:0]
			for _, x := range f[1:] {
				if n, err := strconv.Atoi(x); err == nil {
					ids = append(ids, n)
				}
			}
			continue
		}
		if len(f) < 2 || len(ids) == 0 {
			continue
		}
		if _, err := strconv.Atoi(f[1]); err != nil {
			continue // units row ("ID  W  C")
		}
		ent := f[0] + " " + f[1]
		vals := f[2:]
		if len(vals) != len(ids) {
			continue
		}
		m := map[int]string{}
		for i, id := range ids {
			v := vals[i]
			if strings.EqualFold(v, "N/A") {
				v = ""
			}
			m[id] = v
		}
		s[ent] = m
	}
	return s
}

// GPUValue returns the value of field for "GPU <idx>".
func (s Samples) GPUValue(idx, field int) (string, bool) {
	m, ok := s["GPU "+strconv.Itoa(idx)]
	if !ok {
		return "", false
	}
	v, ok := m[field]
	return v, ok && v != ""
}

// HasGPU reports whether "GPU <idx>" appeared in the samples (a blank value then means
// DCGM has recorded nothing for that field, e.g. no Xid since the watch started).
func (s Samples) HasGPU(idx int) bool {
	_, ok := s["GPU "+strconv.Itoa(idx)]
	return ok
}

// ProfilingStatus checks whether DCGM profiling fields (SM_ACTIVE 1002, TENSOR_ACTIVE 1004)
// can be watched. ok=false with the reason otherwise.
func ProfilingStatus(ctx context.Context) (bool, error) {
	_, err := Dmon(ctx, []int{FieldSMActive, FieldTensorActiv}, 1)
	return err == nil, err
}

// --- helpers ----------------------------------------------------------------------------

// rowCells splits a "| a | b |" table row into trimmed cells; border rows give nil.
func rowCells(t string) []string {
	if !strings.HasPrefix(t, "|") || strings.HasPrefix(t, "|-") || strings.HasPrefix(t, "|=") {
		return nil
	}
	t = strings.TrimSuffix(strings.TrimPrefix(t, "|"), "|")
	parts := strings.Split(t, "|")
	for i := range parts {
		parts[i] = strings.TrimSpace(parts[i])
	}
	return parts
}

func firstWord(s string) string {
	f := strings.Fields(s)
	if len(f) == 0 {
		return ""
	}
	return strings.TrimRight(f[0], ",.:")
}

func firstLine(s string) string {
	s = strings.TrimSpace(s)
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return s[:i]
	}
	return s
}

// withTimeout raises the global per-command timeout for the duration of fn (runx reads
// app.Opts.Timeout on every call). d <= 0 leaves it unchanged.
func withTimeout(d time.Duration, fn func()) {
	if d <= 0 {
		fn()
		return
	}
	old := app.Opts.Timeout
	app.Opts.Timeout = d
	defer func() { app.Opts.Timeout = old }()
	fn()
}
