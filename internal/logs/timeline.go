package logs

import (
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/jadechip/gpudx/internal/ui"
)

// Finding is one conclusion with an explanation and a hint.
type Finding struct {
	Level    ui.Level `json:"-"`
	Severity string   `json:"severity"`
	Text     string   `json:"text"`
	Detail   string   `json:"detail,omitempty"`
	Hint     string   `json:"hint,omitempty"`
}

func finding(l ui.Level, text, detail, hint string) Finding {
	return Finding{Level: l, Severity: l.String(), Text: text, Detail: detail, Hint: hint}
}

// Attempt is one incarnation of the worker gang (torchrun restarts start a new one).
type Attempt struct {
	N        int       `json:"attempt"`
	Start    time.Time `json:"start,omitzero"`
	End      time.Time `json:"end,omitzero"`
	Resume   *int      `json:"resume_step,omitempty"`
	LastStep *int      `json:"last_step,omitempty"`
	Outcome  string    `json:"outcome"`
	Level    ui.Level  `json:"-"`
	Severity string    `json:"severity"`
}

// Run is one job execution: the logs whose time ranges overlap.
type Run struct {
	Files      []string         `json:"files"`
	Start      time.Time        `json:"start,omitzero"`
	End        time.Time        `json:"end,omitzero"`
	HasDate    bool             `json:"-"`
	World      int              `json:"world,omitempty"`
	Culprit    *int             `json:"culprit_rank,omitempty"`
	Blamed     *Blame           `json:"torchrun_root_cause,omitempty"`
	Findings   []Finding        `json:"findings"`
	Attempts   []Attempt        `json:"attempts"`
	Events     []Event          `json:"timeline"` // collapsed rows
	Raw        []Event          `json:"-"`        // one event per rank
	Identities []Identity       `json:"-"`
	Transport  *TransportReport `json:"-"`
	Steps      []Step           `json:"-"`
	Detected   []*Detected      `json:"-"`
}

// Incident is the analysis of a set of logs.
type Incident struct {
	Runs []*Run `json:"runs"`
}

// Analyze detects events in every log, groups logs into runs and derives findings.
func Analyze(logs []*Log) *Incident {
	ds := make([]*Detected, len(logs))
	for i, l := range logs {
		ds[i] = Detect(l)
	}
	inc := &Incident{}
	for _, group := range groupRuns(ds) {
		inc.Runs = append(inc.Runs, buildRun(group))
	}
	return inc
}

func logSpan(l *Log) (time.Time, time.Time) {
	var a, b time.Time
	have := false // clock-only logs live in year 0, which sorts before the zero time
	for i := range l.Lines {
		if l.Lines[i].Exact {
			t := l.Lines[i].Time
			if !have {
				a, b, have = t, t, true
			} else if t.After(b) {
				b = t
			}
		}
	}
	if !have && len(l.Lines) > 0 { // no timestamp at all: it was last written then
		b = l.ModTime
	}
	return a, b
}

// groupRuns puts logs whose time ranges overlap (within 5 minutes) into the same run.
func groupRuns(ds []*Detected) [][]*Detected {
	type span struct {
		d    *Detected
		a, b time.Time
	}
	var spans []span
	for _, d := range ds {
		a, b := logSpan(d.Log)
		spans = append(spans, span{d, a, b})
	}
	sort.SliceStable(spans, func(i, j int) bool { return spans[i].a.Before(spans[j].a) })
	var groups [][]*Detected
	var end time.Time
	agent := 0 // torchrun agent pid of the current group: different agents are different runs
	for _, s := range spans {
		n := len(groups)
		sameAgent := n > 0 && (s.d.AgentPID == 0 || agent == 0 || s.d.AgentPID == agent)
		if n > 0 && sameAgent && !s.a.IsZero() && !end.IsZero() && !s.a.After(end.Add(5*time.Minute)) {
			groups[n-1] = append(groups[n-1], s.d)
			if s.b.After(end) {
				end = s.b
			}
			if agent == 0 {
				agent = s.d.AgentPID
			}
			continue
		}
		groups = append(groups, []*Detected{s.d})
		end = s.b
		agent = s.d.AgentPID
	}
	return groups
}

func buildRun(ds []*Detected) *Run {
	run := &Run{Detected: ds}
	spanned := false
	for _, d := range ds {
		run.Files = append(run.Files, d.Log.Name)
		a, b := logSpan(d.Log)
		if !a.IsZero() || !b.IsZero() {
			if !spanned || a.Before(run.Start) {
				run.Start = a
			}
			if !spanned || b.After(run.End) {
				run.End = b
			}
			spanned = true
		}
		if d.Log.HasDate {
			run.HasDate = true
		}
		run.Identities = append(run.Identities, d.Identities...)
		run.Steps = append(run.Steps, d.Steps...)
		if d.Blamed != nil {
			run.Blamed = d.Blamed
		}
	}
	run.Raw = mergeEvents(ds)
	for _, id := range run.Identities {
		run.World = max(run.World, id.World)
	}
	for _, d := range ds {
		for _, r := range d.Log.PIDRank {
			run.World = max(run.World, r+1)
		}
	}
	run.Events = collapse(run.Raw)
	run.Transport = Transports(ds)
	run.Attempts = attempts(run)
	run.Findings = runFindings(run)
	return run
}

// mergeEvents merges per-log event lists by time, keeping each log's own order.
func mergeEvents(ds []*Detected) []Event {
	idx := make([]int, len(ds))
	var out []Event
	for {
		best := -1
		for i, d := range ds {
			if idx[i] >= len(d.Events) {
				continue
			}
			if best < 0 {
				best = i
				continue
			}
			a, b := d.Events[idx[i]], ds[best].Events[idx[best]]
			if !a.Time.IsZero() && !b.Time.IsZero() && a.Time.Before(b.Time) {
				best = i
			}
		}
		if best < 0 {
			return out
		}
		out = append(out, ds[best].Events[idx[best]])
		idx[best]++
	}
}

var (
	reCollapseNum = regexp.MustCompile(`\b(rank|pid|PID) \d+`)
	reCollapseDur = regexp.MustCompile(`\b\d+h\d\dm\b|\b\d+m\d\ds\b|\b\d+(?:\.\d+)?s\b|\b\d+ms\b`)
)

// collapseKey identifies "the same event" across ranks: rank numbers, pids and
// durations (each rank's watchdog fires a little later) do not matter.
func collapseKey(e *Event) string {
	d := reCollapseNum.ReplaceAllString(e.Detail, "$1 N")
	d = reCollapseDur.ReplaceAllString(d, "D")
	return string(e.Kind) + "|" + e.Title + "|" + d
}

// collapse merges the same event reported by several ranks into one row.
func collapse(evs []Event) []Event {
	var rows []Event
	var keys []string
	for _, e := range evs {
		k := collapseKey(&e)
		merged := false
		for j := len(rows) - 1; j >= 0 && j >= len(rows)-200; j-- {
			r := &rows[j]
			if r.Attempt != e.Attempt || keys[j] != k {
				continue
			}
			wide := e.Kind == KindCommUp || e.Kind == KindTransport || e.Kind == KindLastStep || e.Kind == KindResume || e.Kind == KindStack
			if !wide && !r.Time.IsZero() && !e.Time.IsZero() && absDur(e.Time.Sub(r.Time)) > 30*time.Second {
				continue
			}
			for _, x := range e.Ranks {
				if !containsInt(r.Ranks, x) {
					r.Ranks = append(r.Ranks, x)
				}
			}
			sort.Ints(r.Ranks)
			merged = true
			break
		}
		if !merged {
			e.Ranks = append([]int(nil), e.Ranks...)
			rows = append(rows, e)
			keys = append(keys, k)
		}
	}
	return rows
}

func absDur(d time.Duration) time.Duration {
	if d < 0 {
		return -d
	}
	return d
}

func containsInt(s []int, x int) bool {
	for _, v := range s {
		if v == x {
			return true
		}
	}
	return false
}

// attempts summarises each attempt: when it ran, where it resumed, how it ended.
func attempts(run *Run) []Attempt {
	n := 1
	for _, d := range run.Detected {
		n = max(n, d.Attempts)
	}
	out := make([]Attempt, n)
	for i := range out {
		out[i].N = i
	}
	for _, e := range run.Raw {
		if e.Attempt >= n {
			continue
		}
		a := &out[e.Attempt]
		if e.Exact {
			if a.Start.IsZero() || e.Time.Before(a.Start) {
				a.Start = e.Time
			}
			if e.Time.After(a.End) {
				a.End = e.Time
			}
		}
		if e.Kind == KindResume && e.Step != nil && a.Resume == nil {
			s := *e.Step
			a.Resume = &s
		}
	}
	for _, s := range run.Steps {
		if s.Attempt < n {
			a := &out[s.Attempt]
			if a.LastStep == nil || s.Step > *a.LastStep {
				v := s.Step
				a.LastStep = &v
			}
			if s.Time.IsZero() {
				continue
			}
			if a.Start.IsZero() || s.Time.Before(a.Start) {
				a.Start = s.Time
			}
			if s.Time.After(a.End) {
				a.End = s.Time
			}
		}
	}
	for i := range out {
		out[i].Outcome, out[i].Level = outcome(run.Raw, i, i == n-1)
		out[i].Severity = out[i].Level.String()
	}
	return out
}

func outcome(evs []Event, att int, last bool) (string, ui.Level) {
	pick := func(k Kind) *Event {
		for i := range evs {
			if evs[i].Attempt == att && evs[i].Kind == k {
				return &evs[i]
			}
		}
		return nil
	}
	rankOf := func(e *Event) string {
		if e.Rank >= 0 {
			return fmt.Sprintf(" on rank %d", e.Rank)
		}
		return ""
	}
	if e := pick(KindHeartbeat); e != nil {
		return "killed by the heartbeat monitor at " + hms(e.Time), ui.Bad
	}
	if e := pick(KindInitFail); e != nil {
		return "NCCL init failed" + rankOf(e) + ": " + firstSentence(e.Detail, 70), ui.Bad
	}
	if e := pick(KindTimeout); e != nil {
		return fmt.Sprintf("NCCL watchdog timeout in #%d%s at %s", e.Seq, rankOf(e), hms(e.Time)), ui.Bad
	}
	if e := pick(KindOOM); e != nil {
		return "out of memory" + rankOf(e), ui.Bad
	}
	if e := pick(KindXid); e != nil {
		return e.Title + rankOf(e), ui.Bad
	}
	if e := pick(KindException); e != nil {
		return "exception" + rankOf(e) + ": " + firstSentence(e.Detail, 70), ui.Bad
	}
	if e := pick(KindExit); e != nil {
		return "worker exited" + rankOf(e) + " (" + strings.TrimPrefix(e.Detail, "torchrun saw it exit: ") + ")", ui.Bad
	}
	if pick(KindJobOK) != nil {
		return "succeeded", ui.Good
	}
	if e := pick(KindFault); e != nil {
		return "fault" + rankOf(e) + ", still hanging when the log ends", ui.Bad
	}
	if last {
		return "still running when the log ends", ui.Info
	}
	return "ended", ui.Info
}

func rankText(rs []int) string {
	if len(rs) == 1 {
		return "rank " + strconv.Itoa(rs[0])
	}
	return "ranks " + ui.Ranks(rs)
}

// runFindings derives the conclusions for one run.
func runFindings(run *Run) []Finding {
	var out []Finding
	evs := run.Raw
	first := func(k Kind, pred func(*Event) bool) *Event {
		for i := range evs {
			if evs[i].Kind == k && (pred == nil || pred(&evs[i])) {
				return &evs[i]
			}
		}
		return nil
	}
	all := func(k Kind) []*Event {
		var r []*Event
		for i := range evs {
			if evs[i].Kind == k {
				r = append(r, &evs[i])
			}
		}
		return r
	}

	// 1. Culprit vs the rank torchrun blamed.
	desync := first(KindDesync, func(e *Event) bool { return e.Title == "Desync report: culprit" })
	stuck := first(KindDesync, func(e *Event) bool { return e.Title == "Desync report: stuck rank" })
	fault := first(KindFault, nil)
	timeout := first(KindTimeout, nil)
	mm := findMismatch(evs)
	culprit, why, source := -1, "", ""
	switch {
	case mm != nil:
		// Different element counts for the same collective: the odd one out issued a
		// collective the others never did. Stronger evidence than any desync report,
		// which in this case names the ranks that are merely waiting.
		culprit = mm.culprit
		out = append(out, finding(ui.Bad, mm.text(), mm.detail(),
			fmt.Sprintf("see where rank %d diverged: gpudx logs search --rank %d -p errors -p progress LOGS (and the Flight Recorder: gpudx fr DIR)", culprit, culprit)))
	case desync != nil && desync.Culprit != nil:
		culprit = *desync.Culprit
		why = fmt.Sprintf("finished #%d but never joined #%d", desync.LastDone, desync.Seq)
		source = "named by the NCCL desync report"
		if i := strings.Index(desync.Detail, "reported by "); i >= 0 {
			source += " from " + strings.TrimSuffix(strings.TrimPrefix(desync.Detail[i:], "reported by "), ")") + "'s watchdog"
		}
	case stuck != nil && stuck.Culprit != nil:
		culprit = *stuck.Culprit
		why = fmt.Sprintf("joined #%d but never finished it (the desync report names it); the ranks the watchdog fired on are victims", stuck.Seq)
		var victims []int
		for _, e := range evs {
			if e.Kind == KindTimeout && e.Attempt == stuck.Attempt && e.Rank >= 0 && e.Rank != culprit && !containsInt(victims, e.Rank) {
				victims = append(victims, e.Rank)
			}
		}
		source = "it started the collective but never completed it: stuck inside it or stopped (SIGSTOP, a dead GPU, a blocked host thread)"
		if len(victims) > 0 {
			sort.Ints(victims)
			source += fmt.Sprintf("; the watchdog fired on %s, which were waiting for it", rankText(victims))
		}
	case fault != nil && fault.Rank >= 0:
		culprit = fault.Rank
		why = "logged a FAULT"
		source = "the application said so: " + fault.Detail
	case timeout != nil && run.World > 0:
		// The quiet rank: no error at all while the others timed out.
		noisy := map[int]bool{}
		for _, e := range evs {
			if e.Attempt == timeout.Attempt && e.Level == ui.Bad && e.Rank >= 0 && e.Kind != KindLastStep {
				noisy[e.Rank] = true
			}
		}
		var quiet []int
		for r := 0; r < run.World; r++ {
			if !noisy[r] {
				quiet = append(quiet, r)
			}
		}
		if len(quiet) > 0 && len(quiet) < run.World {
			culprit = quiet[0]
			why = "logged no error while the others timed out"
			source = "the culprit of a hang is usually the quiet one: it is stuck outside NCCL"
			if len(quiet) > 1 {
				culprit = -1
				out = append(out, finding(ui.Bad, fmt.Sprintf("Likely culprits: %s logged no error while the others timed out", rankText(quiet)), "the culprit of a hang is usually quiet: it is stuck outside NCCL", ""))
			}
		}
	}
	if culprit >= 0 && mm != nil {
		c := culprit
		run.Culprit = &c
	} else if culprit >= 0 {
		c := culprit
		run.Culprit = &c
		det := []string{source}
		if fault != nil && fault.Rank == culprit && desync != nil {
			det = append(det, fmt.Sprintf("the app logged at %s: FAULT %s", hms(fault.Time), fault.Detail))
		}
		out = append(out, finding(ui.Bad, fmt.Sprintf("Culprit: rank %d %s", culprit, why), strings.Join(det, "\n"),
			fmt.Sprintf("see what it was doing: gpudx logs search --rank %d -p errors -p progress LOGS (and its Flight Recorder dump: gpudx fr DIR)", culprit)))
	}
	firstExit := first(KindExit, nil)
	if firstExit != nil || run.Blamed != nil {
		blamed, sig, when := -1, "", ""
		if firstExit != nil {
			blamed, sig, when = firstExit.Rank, firstExit.Signal, hms(firstExit.Time)
			if sig == "" && firstExit.ExitCode != nil {
				sig = fmt.Sprintf("exit code %d", *firstExit.ExitCode)
			}
		}
		text := ""
		if firstExit != nil {
			text = fmt.Sprintf("torchrun blamed rank %d (%s) for the first failure at %s", blamed, sig, when)
		}
		if b := run.Blamed; b != nil {
			s := b.Signal
			if s == "" {
				s = fmt.Sprintf("exit code %d", b.ExitCode)
			}
			if text == "" {
				blamed = b.Rank
				text = fmt.Sprintf("torchrun's Root Cause names rank %d (%s)", b.Rank, s)
			} else if b.Rank == blamed {
				text += fmt.Sprintf(" and in its final Root Cause (%s)", s)
			} else {
				text += fmt.Sprintf("; its final Root Cause names rank %d (%s)", b.Rank, s)
			}
		}
		switch {
		case culprit >= 0 && blamed >= 0 && blamed != culprit:
			det := fmt.Sprintf("rank %d is a victim: ", blamed)
			if timeout != nil && timeout.Rank == blamed {
				det += fmt.Sprintf("its NCCL watchdog gave up waiting in #%d and aborted the process (%s). ", timeout.Seq, sigOr(sig, "SIGABRT"))
			}
			det += "torchrun reports whichever process exited first, which in a hang is never the one that is stuck"
			out = append(out, finding(ui.Warn, text+": that is the victim, not the culprit", det, ""))
		case culprit >= 0 && blamed == culprit:
			out = append(out, finding(ui.Info, text+" (same rank as the culprit)", "", ""))
		default:
			out = append(out, finding(ui.Info, text, "", ""))
		}
	}

	// 2. When it hung and how long until the watchdog fired.
	if timeout != nil {
		began := timeout.Time.Add(-time.Duration(timeout.DurMS) * time.Millisecond)
		text := fmt.Sprintf("Hang: collective #%d began ≈%s; the NCCL watchdog fired at %s after %s", timeout.Seq, hms(began), hms(timeout.Time), ui.Dur(time.Duration(timeout.DurMS)*time.Millisecond))
		var det []string
		var lastSteps []string
		for _, e := range run.Events {
			if e.Kind == KindLastStep && e.Attempt == timeout.Attempt && e.Step != nil {
				lastSteps = append(lastSteps, fmt.Sprintf("%s: step %d at %s", rankText(e.Ranks), *e.Step, hms(e.Time)))
			}
		}
		if len(lastSteps) > 0 && len(lastSteps) <= 8 {
			det = append(det, "last step logged before the hang: "+strings.Join(lastSteps, ", "))
		} else if len(lastSteps) > 8 {
			det = append(det, fmt.Sprintf("last steps logged before the hang: %d ranks", len(lastSteps)))
		}
		if fault != nil && fault.Attempt == timeout.Attempt {
			det = append(det, fmt.Sprintf("the app logged FAULT on rank %d at %s", fault.Rank, hms(fault.Time)))
		}
		det = append(det, fmt.Sprintf("%s of wall time passed before anything was reported", ui.Dur(time.Duration(timeout.DurMS)*time.Millisecond)))
		hint := ""
		if timeout.TimeoutMS >= 20*60*1000 {
			hint = fmt.Sprintf("the %s collective timeout is the time every hang wastes; consider init_process_group(timeout=timedelta(minutes=10)) and a stall alert on step progress", ui.Dur(time.Duration(timeout.TimeoutMS)*time.Millisecond))
		}
		out = append(out, finding(ui.Warn, text, strings.Join(det, "\n"), hint))
	}

	// 3. Stale Flight Recorder dump signal after restarts → heartbeat-monitor kill.
	var staleAtt []int
	staleAt := map[int]*Event{}
	for _, e := range all(KindStaleDump) {
		if _, ok := staleAt[e.Attempt]; !ok {
			staleAt[e.Attempt] = e
			staleAtt = append(staleAtt, e.Attempt)
		}
	}
	if len(staleAtt) > 0 {
		var kills []string
		var delays []time.Duration
		for _, a := range staleAtt {
			for _, e := range all(KindHeartbeat) {
				if e.Attempt == a {
					d := e.Time.Sub(staleAt[a].Time)
					delays = append(delays, d)
					kills = append(kills, fmt.Sprintf("attempt %d at %s (%s after its stale signal)", a, hms(e.Time), ui.Dur(d.Round(time.Second))))
					break
				}
			}
		}
		text := fmt.Sprintf("Stale Flight Recorder dump signal in %s %s", pluralWord(len(staleAtt), "attempt", "attempts"), intsText(staleAtt))
		lvl := ui.Warn
		if len(kills) > 0 {
			text = fmt.Sprintf("Restarted workers were killed by a stale dump signal: %s", strings.Join(kills, "; "))
			lvl = ui.Bad
		}
		det := []string{
			"each restart logged \"Observed flight recorder dump signal from another rank via TCPStore\" with \"Last enqueued NCCL work: -1\": nothing had run yet, so the request is left over from the first timeout",
			"torchrun keeps its TCPStore across restarts, so every new process group finds the old dump request, dumps, and the heartbeat monitor then terminates it after TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC (default 480 s) even though training is healthy",
		}
		if len(delays) > 0 && absDur(delays[0]-480*time.Second) < 15*time.Second {
			det = append(det, "the measured delay matches the 480 s heartbeat timeout")
		}
		out = append(out, finding(lvl, text, strings.Join(det, "\n"),
			"restart the whole job (new rendezvous, fresh store) instead of in-place torchrun restarts, or use a store/prefix unique per attempt; as a stopgap set TORCH_NCCL_DUMP_ON_TIMEOUT=0 for restarted attempts (you lose FR dumps)"))
	}

	// 4. Restarts and their outcome.
	if len(run.Attempts) > 1 {
		lastA := run.Attempts[len(run.Attempts)-1]
		final := lastA.Outcome
		lvl := ui.Warn
		if jf := first(KindJobFailed, nil); jf != nil {
			final = "job FAILED at " + hms(jf.Time)
			lvl = ui.Bad
		} else if lastA.Level == ui.Good {
			final = "job succeeded"
		}
		var det []string
		for _, a := range run.Attempts {
			s := fmt.Sprintf("attempt %d", a.N)
			if !a.Start.IsZero() {
				s += " (" + a.Start.Format("15:04:05") + ")"
			}
			s += ": "
			var parts []string
			if a.Resume != nil {
				if *a.Resume == 0 {
					parts = append(parts, "started at step 0")
				} else {
					parts = append(parts, fmt.Sprintf("resumed at step %d", *a.Resume))
				}
			}
			if a.LastStep != nil {
				parts = append(parts, fmt.Sprintf("reached step %d", *a.LastStep))
			}
			parts = append(parts, a.Outcome)
			det = append(det, s+strings.Join(parts, ", "))
		}
		out = append(out, finding(lvl, fmt.Sprintf("torchrun restarted the workers %s; outcome: %s", pluralWord(len(run.Attempts)-1, "time", "times"), final), strings.Join(det, "\n"), ""))
	}

	// 5. Steps lost to restarts.
	var lost []string
	total := 0
	for i := 1; i < len(run.Attempts); i++ {
		a := run.Attempts[i]
		if a.Resume == nil {
			continue
		}
		prev := -1
		for j := i - 1; j >= 0; j-- {
			if run.Attempts[j].LastStep != nil {
				prev = *run.Attempts[j].LastStep
				break
			}
		}
		if prev < 0 {
			continue
		}
		n := prev - *a.Resume
		if n < 0 {
			n = 0
		}
		total += n
		lost = append(lost, fmt.Sprintf("attempt %d resumed at step %d after step %d had been logged (%d lost)", a.N, *a.Resume, prev, n))
	}
	if len(lost) > 0 {
		lvl := ui.Info
		if total > 0 {
			lvl = ui.Warn
		}
		det := lost
		if la := run.Attempts[len(run.Attempts)-1]; la.LastStep != nil && la.Level == ui.Bad {
			det = append(det, fmt.Sprintf("the final attempt reached step %d before it died; anything after its last checkpoint is lost too", *la.LastStep))
		}
		out = append(out, finding(lvl, fmt.Sprintf("Steps redone after restarts: %d", total), strings.Join(det, "\n"), ""))
	}

	// 6. Stack dumps: who was where.
	if f, ok := stackFinding(all(KindStack)); ok {
		out = append(out, f)
	}

	// 7. Transport summary.
	if tr := run.Transport; tr != nil && len(tr.Pairs) > 0 {
		perAtt := map[int]map[string]bool{}
		for _, p := range tr.Pairs {
			if perAtt[p.Attempt] == nil {
				perAtt[p.Attempt] = map[string]bool{}
			}
			perAtt[p.Attempt][p.Transport] = true
		}
		var vias []string
		seen := map[string]bool{}
		for _, p := range tr.Pairs {
			if !seen[p.Transport] {
				seen[p.Transport] = true
				vias = append(vias, p.Transport)
			}
		}
		lvl := ui.Good
		for _, f := range tr.Findings {
			lvl = ui.Worst(lvl, f.Level)
		}
		if lvl == ui.Info {
			lvl = ui.Good
		}
		fam := TransportFamily(vias[0])
		text := "NCCL transport: " + strings.Join(vias, ", ")
		if len(perAtt) > 1 {
			text += fmt.Sprintf(" in all %d attempts that got that far", len(perAtt))
		}
		det := TransportMeaning(fam)
		hint := ""
		for _, f := range tr.Findings {
			if f.Level >= ui.Warn {
				det = f.Text + "\n" + f.Detail
				hint = f.Hint
				break
			}
		}
		out = append(out, finding(lvl, text, det, hint))
	}

	bad := false
	for _, e := range evs {
		if e.Level == ui.Bad {
			bad = true
		}
	}
	if !bad {
		out = append([]Finding{finding(ui.Good, "No incident found: no timeouts, errors, failed workers or restarts", "", "")}, out...)
	}
	return out
}

func sigOr(s, def string) string {
	if s == "" {
		return def
	}
	return s
}

// stackFinding compares the last stack dump of each thread: a process in user code next
// to processes waiting in CUDA/NCCL points at the culprit.
func stackFinding(stacks []*Event) (Finding, bool) {
	if len(stacks) == 0 {
		return Finding{}, false
	}
	last := map[string]*Event{}
	count := map[string]int{}
	var order []string
	for _, e := range stacks {
		if _, ok := last[e.Thread]; !ok {
			order = append(order, e.Thread)
		}
		last[e.Thread] = e
		count[e.Thread]++
	}
	var waiting, user []string
	for _, th := range order {
		e := last[th]
		desc := fmt.Sprintf("thread %s in %s (%d dump%s)", th, e.Frame, count[th], plural(count[th]))
		if e.Rank >= 0 {
			desc = fmt.Sprintf("rank %d ", e.Rank) + desc
		}
		if isWaitFrame(e.Frame) {
			waiting = append(waiting, desc)
		} else {
			user = append(user, desc)
		}
	}
	var det []string
	for _, u := range user {
		det = append(det, "in application code: "+u)
	}
	for _, w := range waiting {
		det = append(det, "waiting on GPU/NCCL: "+w)
	}
	lvl := ui.Info
	text := fmt.Sprintf("Stack dumps from %d process%s", len(order), plural2(len(order)))
	if len(user) > 0 && len(waiting) > 0 {
		lvl = ui.Warn
		text += ": one is in application code while the others wait on the GPU, so the one in application code is the likely culprit"
	}
	return finding(lvl, text, strings.Join(det, "\n"), "map threads to ranks with py-spy dump --pid PID on each worker, or run with faulthandler output prefixed by rank"), true
}

func isWaitFrame(f string) bool {
	f = strings.ToLower(f)
	for _, w := range []string{"synchronize", "wait", "all_reduce", "allreduce", "barrier", "broadcast", "all_gather", "reduce_scatter", "backward", "_run_backward", "recv", "send"} {
		if strings.Contains(f, w) {
			return true
		}
	}
	return false
}

func plural2(n int) string {
	if n == 1 {
		return ""
	}
	return "es"
}

func pluralWord(n int, one, many string) string {
	if n == 1 {
		return "1 " + one
	}
	return strconv.Itoa(n) + " " + many
}

func intsText(xs []int) string {
	var s []string
	for _, x := range xs {
		s = append(s, strconv.Itoa(x))
	}
	return strings.Join(s, ", ")
}

// --- rendering ---

// TimelineOpts controls RenderTimeline.
type TimelineOpts struct {
	Ranks   map[int]bool // only events of these ranks (and job-level ones)
	Attempt int          // -1 = all
	Full    bool         // do not truncate details
}

// RenderIncident prints every run's timeline and findings.
func RenderIncident(inc *Incident, o TimelineOpts) {
	for i, run := range inc.Runs {
		if i > 0 {
			ui.Println()
		}
		renderRun(run, o, len(inc.Runs) > 1, i+1)
	}
}

func renderRun(run *Run, o TimelineOpts, multi bool, n int) {
	head := "Incident timeline"
	if multi {
		head = fmt.Sprintf("Run %d", n)
	}
	parts := []string{strings.Join(run.Files, ", ")}
	if !run.Start.IsZero() {
		span := run.Start.Format("15:04:05") + " → " + run.End.Format("15:04:05")
		if run.HasDate {
			span = run.Start.Format("2006-01-02 ") + span
		} else if run.Start.Year() != 0 {
			span = run.Start.Format("Jan 2 ") + span
		}
		parts = append(parts, span+" ("+ui.Dur(run.End.Sub(run.Start))+")")
	}
	if run.World > 0 {
		parts = append(parts, pluralWord(run.World, "rank", "ranks"))
	}
	if len(run.Attempts) > 1 {
		parts = append(parts, pluralWord(len(run.Attempts), "attempt", "attempts"))
	}
	ui.Println(ui.Accent(head) + ui.Dim(" · "+strings.Join(parts, " · ")))

	t := ui.NewTable("TIME", "+Δ", "RANK", "EVENT", "DETAIL").AlignRight(1).Compact()
	var prev time.Time
	// Give the detail column whatever the other columns leave.
	titleW, rankW := 5, 4
	for _, e := range run.Events {
		titleW = max(titleW, utf8.RuneCountInString(e.Title)+2)
		rankW = max(rankW, utf8.RuneCountInString(stripANSI(ranksCell(e, run.World))))
	}
	detailW := max(30, ui.Width()-(12+8+rankW+titleW)-16)
	rows := 0
	for _, e := range run.Events {
		if o.Attempt >= 0 && e.Attempt != o.Attempt {
			continue
		}
		if o.Ranks != nil && len(e.Ranks) > 0 {
			keep := false
			for _, r := range e.Ranks {
				if o.Ranks[r] {
					keep = true
				}
			}
			if !keep {
				continue
			}
		}
		ts := clockText(e.Time)
		if !e.Exact {
			ts = ui.Dim(ts)
		}
		delta := ""
		if !prev.IsZero() && !e.Time.IsZero() {
			d := e.Time.Sub(prev)
			switch {
			case d < time.Second:
				delta = ui.Dim("·")
			case d >= 5*time.Minute:
				delta = ui.C(ui.Warn, "+"+ui.Dur(d.Round(time.Second)))
			case d >= time.Minute:
				delta = "+" + ui.Dur(d.Round(time.Second))
			default:
				delta = ui.Dim("+" + ui.Dur(d.Round(100*time.Millisecond)))
			}
		}
		if !e.Time.IsZero() && e.Time.After(prev) {
			prev = e.Time
		}
		ev := ui.Icon(e.Level) + " " + ui.Style(e.Level).Render(e.Title)
		if e.Level == ui.Unknown || e.Level == ui.Info {
			ev = ui.Icon(e.Level) + " " + e.Title
		}
		if e.Kind == KindRestart {
			ev = ui.Accent("↻ " + e.Title)
		}
		detail := e.Detail
		if !o.Full {
			detail = truncate(detail, detailW)
		}
		t.Row(ts, delta, ranksCell(e, run.World), ev, detail)
		rows++
	}
	if rows == 0 {
		ui.Println(ui.Dim("  no events matched"))
	} else {
		cap := "times from the log (dim = inherited from the line above) · ranks reporting the same event share a row"
		t.Caption(cap)
		t.Print()
	}
	ui.Section("Findings")
	renderFindingList(run.Findings)
}

func ranksCell(e Event, world int) string {
	switch {
	case len(e.Ranks) == 0 && e.Agent:
		return ui.Dim("agent")
	case len(e.Ranks) == 0:
		return ui.Dim("-")
	case len(e.Ranks) == 1:
		return rankBadge(e.Ranks[0], 0)
	case world > 0 && len(e.Ranks) == world:
		return "all"
	}
	s := ui.Ranks(e.Ranks)
	if len(s) > 14 {
		return fmt.Sprintf("%d ranks", len(e.Ranks))
	}
	return s
}

func truncate(s string, n int) string {
	if utf8.RuneCountInString(s) <= n {
		return s
	}
	r := []rune(s)
	return string(r[:n-1]) + "…"
}

func renderFindingList(fs []Finding) {
	var hints []string
	for _, f := range fs {
		text := f.Text
		if i := strings.Index(text, ": "); i > 0 && i < 10 {
			text = ui.Style(f.Level).Render(text[:i+1]) + text[i+1:]
		}
		ui.Finding(f.Level, "%s", text)
		for _, line := range strings.Split(f.Detail, "\n") {
			if line != "" {
				ui.Println("  " + ui.Dim(line))
			}
		}
		if f.Hint != "" {
			hints = append(hints, f.Hint)
		}
	}
	for _, h := range hints {
		ui.Hint("%s", h)
	}
}

// hms formats a time for findings (seconds are precise enough there).
func hms(t time.Time) string {
	if t.IsZero() {
		return "?"
	}
	return t.Format("15:04:05")
}

func stripANSI(s string) string { return reANSI.ReplaceAllString(s, "") }

// mismatch is one collective sequence number that ranks ran with different operations or
// sizes: they were in different collectives, so the odd rank out took another code path.
type mismatch struct {
	seq     int64
	groups  []mmGroup // biggest first
	culprit int       // -1 when there is no single odd rank out
}

type mmGroup struct {
	op    string
	numel int64
	ranks []int
}

func (g mmGroup) what(withOp bool) string {
	s := ""
	if withOp {
		s = g.op + " of "
	}
	if g.numel > 0 {
		return s + commas(g.numel) + " " + pluralNoun(g.numel, "element", "elements")
	}
	return strings.TrimSuffix(s, " of ")
}

func pluralNoun(n int64, one, many string) string {
	if n == 1 {
		return one
	}
	return many
}

// findMismatch looks for watchdog timeouts of the same sequence number with different
// element counts (or operations) across ranks.
func findMismatch(evs []Event) *mismatch {
	type key struct {
		att int
		seq int64
	}
	var order []key
	byKey := map[key][]*Event{}
	for i := range evs {
		e := &evs[i]
		if e.Kind != KindTimeout || e.Rank < 0 {
			continue
		}
		k := key{e.Attempt, e.Seq}
		if _, ok := byKey[k]; !ok {
			order = append(order, k)
		}
		byKey[k] = append(byKey[k], e)
	}
	for _, k := range order {
		var groups []mmGroup
		for _, e := range byKey[k] {
			found := false
			for gi := range groups {
				g := &groups[gi]
				if g.op == e.Op && (g.numel == e.Numel || g.numel == 0 || e.Numel == 0) {
					if !containsInt(g.ranks, e.Rank) {
						g.ranks = append(g.ranks, e.Rank)
					}
					found = true
					break
				}
			}
			if !found {
				groups = append(groups, mmGroup{op: e.Op, numel: e.Numel, ranks: []int{e.Rank}})
			}
		}
		if len(groups) < 2 {
			continue
		}
		sort.SliceStable(groups, func(i, j int) bool { return len(groups[i].ranks) > len(groups[j].ranks) })
		for gi := range groups {
			sort.Ints(groups[gi].ranks)
		}
		m := &mismatch{seq: k.seq, groups: groups, culprit: -1}
		last := groups[len(groups)-1]
		if len(groups) == 2 && len(last.ranks) == 1 && len(groups[0].ranks) > 1 {
			m.culprit = last.ranks[0]
		}
		return m
	}
	return nil
}

func (m *mismatch) text() string {
	withOp := false
	for _, g := range m.groups[1:] {
		if g.op != m.groups[0].op {
			withOp = true
		}
	}
	var parts []string
	for i := len(m.groups) - 1; i >= 0; i-- { // odd one out first
		g := m.groups[i]
		w := g.what(withOp || i == len(m.groups)-1)
		if g.numel == 0 && !withOp {
			w = g.op + " (size not logged)"
		}
		parts = append(parts, fmt.Sprintf("%s ran %s", rankText(g.ranks), w))
	}
	s := fmt.Sprintf("Collective mismatch at #%d: %s", m.seq, strings.Join(parts, ", "))
	if m.culprit >= 0 {
		s += fmt.Sprintf(" → rank %d took a different code path (culprit)", m.culprit)
	}
	return s
}

func (m *mismatch) detail() string {
	return "the watchdog fired on every rank in the same collective number, but with different sizes: the ranks were in different collectives " +
		"that happened to share a sequence number, so the odd one out issued a collective the others never called (an extra or missing " +
		"all_reduce/barrier in a rank-dependent branch)\n" +
		"ranks a desync report lists as \"joined but didn't finish\" here are the victims, waiting for the odd rank"
}
