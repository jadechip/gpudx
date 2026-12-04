package around

import (
	"context"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/jadechip/gpudx/internal/report"
	"github.com/jadechip/gpudx/internal/runx"
)

var (
	// Launchers and GPU tools always count; python only as a launcher's child or when it
	// runs a script (infra daemons written in python run neither).
	reLauncher = regexp.MustCompile(`(?i)(?:^|[\s/])(?:torchrun|deepspeed|accelerate|mpirun|mpiexec|srun|\w+_perf|nccl[\w-]*)(?:\s|$)|torch\.distributed\.(?:run|launch)|-m\s+(?:torch\.distributed|deepspeed|accelerate)`)
	rePython   = regexp.MustCompile(`(?:^|[\s/])python[\d.]*(?:\s|$)`)
	reScript   = regexp.MustCompile(`\S+\.py(?:\s|$)`)
	reNotJob   = regexp.MustCompile(`(?i)jupyter|syncthing|ipykernel|tensorboard|notebook|code-server|vscode|supervisord|unattended|networkd|prometheus|dcgm|log-tee|fastapi|uvicorn|gunicorn|grep `)
	reSecret   = regexp.MustCompile(`(?i)((?:^|[\s"'])-{0,2}[\w.-]*(?:token|key|secret|passw(?:or)?d|auth|credential)[\w.-]*)(=|\s+)([^\s"']+)`)
	rePSLine   = regexp.MustCompile(`^\s*(\d+)\s+(\d+)\s+([A-Z][a-z]{2} [A-Z][a-z]{2} [ \d]\d \d\d:\d\d:\d\d \d{4})\s+(\S+)\s+(.*)$`)
)

// Redact hides the values of anything named like a token, key, secret or password.
func Redact(s string) string { return reSecret.ReplaceAllString(s, "${1}${2}REDACTED") }

// psFilter keeps the header and GPU-job processes only, redacted, so neither the
// terminal nor a recorded fixture ever sees other processes' command lines.
func psFilter(out string) string {
	lines := strings.Split(out, "\n")
	launcher := map[string]bool{}
	type cand struct{ line, pid, ppid, args string }
	var cands []cand
	var keep []string
	for i, line := range lines {
		if i == 0 && strings.Contains(line, "PID") {
			keep = append(keep, line)
			continue
		}
		m := rePSLine.FindStringSubmatch(line)
		if m == nil || reNotJob.MatchString(m[5]) {
			continue
		}
		if reLauncher.MatchString(m[5]) {
			launcher[m[1]] = true
		}
		cands = append(cands, cand{line, m[1], m[2], m[5]})
	}
	for _, c := range cands {
		py := rePython.MatchString(c.args)
		if launcher[c.pid] || (py && (launcher[c.ppid] || reScript.MatchString(c.args))) {
			keep = append(keep, Redact(c.line))
		}
	}
	return strings.Join(keep, "\n") + "\n"
}

type proc struct {
	PID     int       `json:"pid"`
	Started time.Time `json:"started"`
	Elapsed string    `json:"elapsed"`
	Args    string    `json:"args"`
}

// probeProcs lists GPU-job processes (python, torchrun, nccl-tests, ...) and marks those
// that started inside the window. ps only sees processes that are still running.
func probeProcs(ctx context.Context, from, to time.Time, sec *report.Section) []Event {
	res, err := runx.RunFiltered(ctx, psFilter, "ps", "-eo", "pid,ppid,lstart,etime,args")
	if err != nil {
		sec.Skipped = whyFailed("ps", res, err)
		return nil
	}
	sec.Source("ps -eo pid,ppid,lstart,etime,args (GPU-job processes only, secrets redacted)")
	var procs []proc
	for _, line := range strings.Split(res.Stdout, "\n") {
		m := rePSLine.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		t, err := time.Parse("Mon Jan _2 15:04:05 2006", m[3])
		if err != nil {
			continue
		}
		pid, _ := strconv.Atoi(m[1])
		procs = append(procs, proc{PID: pid, Started: t, Elapsed: m[4], Args: Redact(m[5])})
	}
	var evs []Event
	t := report.NewTable("PID", "STARTED", "RUNNING FOR", "COMMAND")
	t.Title = "GPU-job processes running now"
	t.AlignRight = []int{0}
	for _, p := range procs {
		in := !p.Started.Before(from) && !p.Started.After(to)
		started := report.C(report.None, p.Started.Format("2006-01-02 15:04:05"))
		if in {
			started = report.C(report.Warn, p.Started.Format("15:04:05")+" ◀ in window")
			evs = append(evs, Event{T: p.Started, Source: "ps", What: fmt.Sprintf("Process %d started", p.PID), Detail: trunc(p.Args, 100), Sev: report.Info, Ref: "ps"})
		}
		if len(t.Rows) < 12 {
			t.RowCells(report.C(report.None, strconv.Itoa(p.PID)), started, report.C(report.None, p.Elapsed), report.C(report.None, trunc(p.Args, 90)))
		}
	}
	sec.Data = procs
	switch {
	case len(procs) == 0:
		sec.Summary = "no GPU-job processes are running now"
	case len(evs) == 0:
		sec.Summary = fmt.Sprintf("%d running, none started in the window", len(procs))
	default:
		sec.Summary = fmt.Sprintf("%d running, %d started in the window", len(procs), len(evs))
	}
	if len(procs) > 0 {
		sec.AddTable(t)
	}
	sec.Notes = append(sec.Notes, "ps only sees processes that are still running: workers that crashed or were replaced in the window are gone (the logs and Prometheus show those)")
	return evs
}
