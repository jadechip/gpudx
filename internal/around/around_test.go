package around

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/jadechip/gpudx/internal/logs"
	"github.com/jadechip/gpudx/internal/prom"
	"github.com/jadechip/gpudx/internal/report"
)

const (
	fx4     = "../../testdata/vast-a100x4/"
	log0726 = fx4 + "logs/20261120-072337-drill.log"
	log0947 = fx4 + "logs/20261120-094429-drill.log"
	log1022 = fx4 + "logs/20261120-102041-drill.log"
)

var now = time.Date(2026, 11, 20, 12, 0, 0, 0, time.UTC)

func TestParseClock(t *testing.T) {
	cases := []struct {
		in      string
		want    string // 15:04:05 or full RFC3339 when dated
		hasDate bool
		bad     bool
	}{
		{"07:26", "07:26:00", false, false},
		{"7:26:40", "07:26:40", false, false},
		{"07:26:40.5", "07:26:40", false, false},
		{"2026-11-20 07:26", "2026-11-20T07:26:00Z", true, false},
		{"2026-11-20T07:26:40", "2026-11-20T07:26:40Z", true, false},
		{"2026-11-20T14:26:40+07:00", "2026-11-20T07:26:40Z", true, false},
		{"2026-11-20T07:26:40Z", "2026-11-20T07:26:40Z", true, false},
		{"25:00", "", false, true},
		{"yesterday", "", false, true},
	}
	for _, c := range cases {
		got, err := ParseClock(c.in)
		if (err != nil) != c.bad {
			t.Errorf("%q: err %v", c.in, err)
			continue
		}
		if c.bad {
			continue
		}
		s := got.T.Format("15:04:05")
		if c.hasDate {
			s = got.T.Format(time.RFC3339)
		}
		if s != c.want || got.HasDate != c.hasDate {
			t.Errorf("%q: got %s (date %v), want %s", c.in, s, got.HasDate, c.want)
		}
	}
}

func TestResolveDateFromLogsAndToday(t *testing.T) {
	ls, err := logs.Read([]string{log0726}, nil)
	if err != nil {
		t.Fatal(err)
	}
	runs := logs.Analyze(ls).Runs
	c, _ := ParseClock("07:26")
	// glog lines only carry month and day; the year comes from the file name.
	at, how := c.Resolve(runs, time.Date(2031, 1, 5, 0, 0, 0, 0, time.UTC), 5*time.Minute)
	if at.Format(time.RFC3339) != "2026-11-20T07:26:00Z" || !strings.Contains(how, "logs") {
		t.Errorf("from logs: %s (%s)", at, how)
	}
	c, _ = ParseClock("23:00")
	at, how = c.Resolve(nil, time.Date(2026, 11, 20, 5, 0, 0, 0, time.UTC), 5*time.Minute)
	if at.Format(time.RFC3339) != "2026-11-19T23:00:00Z" || !strings.Contains(how, "yesterday") {
		t.Errorf("no logs, future clock → yesterday: %s (%s)", at, how)
	}
}

func investigate(t *testing.T, fixtures, tm, log string) (*report.Doc, *Result) {
	t.Helper()
	return investigateAt(t, fixtures, tm, log, 5*time.Minute, now)
}

func investigateAt(t *testing.T, fixtures, tm, log string, w time.Duration, when time.Time) (*report.Doc, *Result) {
	t.Helper()
	t.Setenv("GPUDX_FIXTURES", fixtures)
	t.Setenv(prom.EnvURL, "")
	var paths []string
	if log != "" {
		paths = []string{log}
	}
	doc, res, err := Investigate(context.Background(), Options{Time: tm, Paths: paths, Window: w, Now: when})
	if err != nil {
		t.Fatal(err)
	}
	return doc, res
}

func section(doc *report.Doc, id string) *report.Section {
	for _, s := range doc.Sections {
		if s.ID == id {
			return s
		}
	}
	return nil
}

func findingWith(s *report.Section, sub string) *report.Finding {
	for i := range s.Findings {
		if strings.Contains(s.Findings[i].Title, sub) {
			return &s.Findings[i]
		}
	}
	return nil
}

// The 07:26 crash, replayed from the Prometheus answers recorded on the box.
func TestAround0726Crash(t *testing.T) {
	doc, res := investigate(t, fx4+"prom-0726", "07:26", log0726)
	if len(doc.QA) != 3 || doc.QA[0].A != "throughput dropped to 0 at 07:26:49 (last step 1500 at 07:26:44)" {
		t.Fatalf("QA = %+v", doc.QA)
	}
	if !strings.HasPrefix(doc.QA[1].A, "rank 2 exited with ValueError('shard-00006.tar: corrupt record") {
		t.Errorf("why = %q", doc.QA[1].A)
	}
	if !strings.HasPrefix(doc.QA[2].A, "yes: resumed from step 1500 at 07:26:55, 6 s down") {
		t.Errorf("recovered = %q", doc.QA[2].A)
	}
	main := section(doc, "around")
	head := main.Findings[0].Title
	for _, want := range []string{"Throughput dropped to 0 at 07:26:49: rank 2 exited with ValueError('shard-00006.tar", "torchrun restarted at 07:26:52",
		"training resumed from checkpoint step 1500 at 07:26:55", "~6 s lost, 36 steps redone"} {
		if !strings.Contains(head, want) {
			t.Errorf("headline lacks %q:\n%s", want, head)
		}
	}
	if f := findingWith(main, "DCGM: all 4 GPUs util 100%→"); f == nil || !strings.Contains(f.Title, "GPU 2 (rank 2) first") {
		t.Errorf("GPU util finding: %+v", main.Findings)
	}
	if findingWith(main, "127.0.0.1:8002 (rank 2) stopped answering at 07:26:50, back by 07:26:55") == nil {
		t.Errorf("target gap: %+v", main.Findings)
	}
	if o := res.Logs.Outage; o == nil || !o.PrevExact || o.PrevMax != 1536 || o.Redone == nil || *o.Redone != 36 {
		t.Errorf("outage = %+v", res.Logs.Outage)
	}
	// The merged timeline has every source, in order, with the target time marked.
	srcs := map[string]bool{}
	for i, e := range res.Events {
		srcs[e.Source] = true
		if i > 0 && e.T.Before(res.Events[i-1].T) {
			t.Errorf("timeline out of order at %d", i)
		}
	}
	for _, s := range []string{"log", "torchrun", "dcgm", "prom"} {
		if !srcs[s] {
			t.Errorf("no %s events", s)
		}
	}
	tl := main.Tables[0]
	marked := false
	for _, r := range tl.Rows {
		if strings.Contains(r[2].Text, "the time you asked about") && r[0].Text == "07:26:00" {
			marked = true
		}
	}
	if !marked {
		t.Error("target time not marked in the timeline")
	}
	if k := section(doc, "around-kernel"); !strings.Contains(k.Skipped, "Operation not permitted") || !strings.Contains(k.Skipped, "no kernel messages in the journal") {
		t.Errorf("kernel skipped = %q", k.Skipped)
	}
	if p := section(doc, "around-procs"); p.Summary != "no GPU-job processes are running now" {
		t.Errorf("procs = %+v", p)
	}
	// The metrics panel marks the target time in every sparkline.
	met := section(doc, "around-metrics")
	if len(met.Tables) == 0 || !strings.Contains(met.Tables[0].Rows[0][2].Text, "┃") {
		t.Fatalf("metrics panel: %+v", met)
	}
	if doc.ExitCode() != 2 {
		t.Errorf("exit code %d", doc.ExitCode())
	}
	txt := doc.String()
	if strings.Contains(txt, "NotebookApp") || strings.Contains(txt, "apikey") {
		t.Error("secret-looking text in output")
	}
}

// The 09:47 hang: rank 3 was frozen (SIGSTOP); its GPU went idle while the others spun.
func TestAround0947Hang(t *testing.T) {
	doc, _ := investigate(t, fx4+"prom-0947", "09:47", log0947)
	if doc.QA[1].A != "rank 3 joined #3939 but never finished it (the desync report names it)" {
		t.Errorf("why = %q", doc.QA[1].A)
	}
	main := section(doc, "around")
	if !strings.Contains(main.Findings[0].Title, "the NCCL watchdog fired at 09:57:15 after 10m00s") || !strings.Contains(main.Findings[0].Title, "resumed from checkpoint step 1300 at 09:58:51") {
		t.Errorf("headline = %s", main.Findings[0].Title)
	}
	if f := findingWith(main, "GPU 3 (rank 3) went idle at 09:47:20 while the other GPUs stayed busy"); f == nil || !f.Preliminary {
		t.Errorf("idle-GPU finding: %+v", main.Findings)
	}
	if f := findingWith(main, "127.0.0.1:8003 (rank 3) stopped answering at 09:47:19 and was still down"); f == nil || f.Severity != report.Bad {
		t.Errorf("frozen target: %+v", main.Findings)
	}
	for _, f := range main.Findings {
		if strings.Contains(f.Title, "09:44:1") {
			t.Errorf("the previous job's exit at 09:44 is not about this question: %s", f.Title)
		}
	}
}

// The 10:22 mismatch: every GPU at 100% util but at idle power while they wait.
func TestAround1022Mismatch(t *testing.T) {
	doc, _ := investigate(t, fx4+"prom-1022", "10:22", log1022)
	if !strings.HasPrefix(doc.QA[1].A, "Collective mismatch at #3157: rank 1 ran ALLREDUCE of 7 elements") {
		t.Errorf("why = %q", doc.QA[1].A)
	}
	main := section(doc, "around")
	if !strings.Contains(main.Findings[0].Title, "≥50 steps redone") {
		t.Errorf("headline = %s", main.Findings[0].Title)
	}
	if findingWith(main, "while utilization stayed high: the GPUs are spinning in NCCL kernels") == nil {
		t.Errorf("power/util finding missing: %+v", main.Findings)
	}
}

func TestAroundWithoutPrometheusOrLogsCoverage(t *testing.T) {
	doc, res := investigate(t, t.TempDir(), "07:26", log0726)
	if m := section(doc, "around-metrics"); !strings.Contains(m.Skipped, "no Prometheus at http://127.0.0.1:9090") {
		t.Errorf("metrics skipped = %q", m.Skipped)
	}
	if res.Logs.Outage == nil || res.Logs.Outage.PrevExact || !strings.Contains(section(doc, "around").Findings[0].Title, "≥0 steps redone") {
		t.Errorf("without Prometheus the redone count is a lower bound: %+v", section(doc, "around").Findings[0].Title)
	}
	doc, _ = investigate(t, t.TempDir(), "05:00", log0726)
	if l := section(doc, "around-logs"); !strings.Contains(l.Skipped, "do not cover") {
		t.Errorf("logs skipped = %q", l.Skipped)
	}
}

func TestPsFilterKeepsJobsAndRedacts(t *testing.T) {
	ps := `    PID    PPID                  STARTED     ELAPSED COMMAND
    272       1 Fri Nov 20 07:21:50 2026    03:58:19 /usr/bin/python3 /usr/local/bin/jupyter-notebook --NotebookApp.token=abc123secret --port 8080
    481     368 Fri Nov 20 07:21:54 2026    03:58:14 /usr/bin/syncthing serve --gui-apikey=SYNCKEY42 --no-browser
    380     355 Fri Nov 20 07:21:54 2026    03:58:14 python3 /usr/local/bin/log-tee /var/log/portal/caddy.log
   2294    2290 Fri Nov 20 07:23:37 2026    00:10:00 /venv/lab/bin/python /venv/lab/bin/torchrun --standalone --nproc-per-node=4 trainer.py
   2363    2294 Fri Nov 20 07:23:38 2026    00:09:59 /venv/lab/bin/python -u trainer.py --hf-token hf_SECRET --lr 1e-4
   2400    2294 Fri Nov 20 07:23:38 2026    00:09:59 /venv/lab/bin/python -c import x
   3000       1 Fri Nov 20 07:30:00 2026    00:00:05 /opt/nccl-tests/build/all_reduce_perf -b 8M -e 1G
   3100       1 Fri Nov 20 07:30:00 2026    00:00:05 env WANDB_API_KEY=k123 python3 train.py
`
	out := psFilter(ps)
	for _, gone := range []string{"abc123secret", "SYNCKEY42", "hf_SECRET", "k123", "jupyter", "syncthing", "log-tee"} {
		if strings.Contains(out, gone) {
			t.Errorf("filtered ps still contains %q:\n%s", gone, out)
		}
	}
	for _, kept := range []string{"torchrun --standalone", "-u trainer.py --hf-token REDACTED", "python -c import x", "all_reduce_perf", "WANDB_API_KEY=REDACTED python3 train.py"} {
		if !strings.Contains(out, kept) {
			t.Errorf("filtered ps lacks %q:\n%s", kept, out)
		}
	}
}

func TestDetectSparkAndBlips(t *testing.T) {
	t0 := time.Date(2026, 11, 20, 7, 21, 0, 0, time.UTC)
	at := t0.Add(5 * time.Minute)
	var ss []prom.Sample
	for i := 0; i < 120; i++ {
		v := 100.0
		switch {
		case i == 20: // a one-sample blip just over the threshold: noise
			v = 70
		case i >= 70 && i < 72: // the real drop
			v = 10
		}
		ss = append(ss, prom.Sample{T: t0.Add(time.Duration(i) * 5 * time.Second), V: v})
	}
	d := metricDef{Label: "util", Unit: "%", Abs: 25, Zero: true}
	cs := detect(ss, t0, at, d)
	if len(cs) != 1 || cs[0].From != 100 || cs[0].To != 10 || !cs[0].Start.Equal(t0.Add(350*time.Second)) || !cs[0].Back.Equal(t0.Add(360*time.Second)) {
		t.Fatalf("changes = %+v", cs)
	}
	sp := spark(ss, t0, t0.Add(10*time.Minute), at, 48, true)
	if n := len([]rune(sp)); n != 49 || []rune(sp)[24] != '┃' || !strings.ContainsAny(sp, "▁▂") {
		t.Errorf("spark %q (%d runes)", sp, n)
	}
	// A series already off its normal level when the window opens is a level, not a change.
	ss2 := []prom.Sample{{T: t0, V: 0}, {T: t0.Add(5 * time.Second), V: 0}, {T: t0.Add(10 * time.Second), V: 100}}
	for i := 3; i < 60; i++ {
		ss2 = append(ss2, prom.Sample{T: t0.Add(time.Duration(i) * 5 * time.Second), V: 100})
	}
	if cs := detect(ss2, t0, at, d); len(cs) != 0 {
		t.Errorf("level at window start reported as change: %+v", cs)
	}
}

func TestRateCountsNewStepsOnly(t *testing.T) {
	ls, _ := logs.Read([]string{log0726}, nil)
	at := time.Date(2026, 11, 20, 7, 26, 0, 0, time.UTC)
	f := probeLogs(ls, at, 5*time.Minute, at.Add(5*time.Minute), now, &report.Section{})
	if f.Before < 7.9 || f.Before > 8.5 || f.After < 7.5 || f.After >= f.Before {
		t.Errorf("before %.2f after %.2f", f.Before, f.After)
	}
}

// The 11:49 sigstop drill, asked about at 11:50:46 while rank 2 was still frozen: the window
// stops at now, the stall is found (the run started after 11:49, so there is no "before"),
// and nothing is called "disappeared" just because the future has no samples.
func TestAround1149StallStillOngoing(t *testing.T) {
	when := time.Date(2026, 11, 20, 11, 50, 46, 0, time.UTC)
	doc, res := investigateAt(t, fx4+"prom-1149", "11:49", fx4+"prom-1149/20261120-114922-sigstop-at-115046.log", 3*time.Minute, when)
	if !res.UntilNow || !res.To.Equal(when) || !strings.Contains(doc.Subtitle, "now (11:50:46)") {
		t.Errorf("window = %v → %v (until now %v), subtitle %q", res.From, res.To, res.UntilNow, doc.Subtitle)
	}
	if doc.QA[0].A != "training stalled at 11:49:53 (last step 150 at 11:49:47; normally a step line every 6.0s)" {
		t.Errorf("changed = %q", doc.QA[0].A)
	}
	if !strings.HasPrefix(doc.QA[1].A, "rank 2 logged FAULT sigstop at step 200") {
		t.Errorf("why = %q", doc.QA[1].A)
	}
	if !strings.HasPrefix(doc.QA[2].A, "not yet: still stalled now (11:50:46)") || doc.QA[2].Severity != report.Bad {
		t.Errorf("recovered = %+v", doc.QA[2])
	}
	head := section(doc, "around").Findings[0].Title
	for _, want := range []string{"Training stalled at 11:49:53: rank 2 logged FAULT sigstop", "scrape target 127.0.0.1:8002 (rank 2) stopped answering at 11:49:55", "still stalled now (11:50:46)"} {
		if !strings.Contains(head, want) {
			t.Errorf("headline lacks %q:\n%s", want, head)
		}
	}
	if findingWith(section(doc, "around"), "GPU 2 went idle at 11:49:55") == nil {
		t.Errorf("idle GPU 2: %+v", section(doc, "around").Findings)
	}
	txt := doc.String()
	for _, bad := range []string{"disappeared", "11:52:00", "No throughput drop", "fAULT"} {
		if strings.Contains(txt, bad) {
			t.Errorf("output contains %q", bad)
		}
	}
}

// The same stall asked about afterwards: steps resumed without a restart.
func TestAround1149StallRecoveredWithoutRestart(t *testing.T) {
	when := time.Date(2026, 11, 20, 11, 53, 0, 0, time.UTC)
	doc, res := investigateAt(t, fx4+"prom-1149", "11:49", fx4+"logs/20261120-114922-sigstop.log", 3*time.Minute, when)
	if res.UntilNow {
		t.Error("the window ended before now")
	}
	if doc.QA[2].A != "yes: steps resumed at 11:50:52 without a restart (stalled 59 s)" || doc.QA[2].Severity != report.OK {
		t.Errorf("recovered = %+v", doc.QA[2])
	}
	if head := section(doc, "around").Findings[0].Title; !strings.Contains(head, "steps resumed at 11:50:52 after 59 s, no restart") {
		t.Errorf("headline = %s", head)
	}
}

// Without logs, the stall comes from Prometheus' step rate, and it focuses the GPU and
// scrape-target findings.
func TestAround1149StallFromPrometheusOnly(t *testing.T) {
	old := DiscoverLogs
	DiscoverLogs = nil
	defer func() { DiscoverLogs = old }()
	when := time.Date(2026, 11, 20, 11, 50, 46, 0, time.UTC)
	doc, _ := investigateAt(t, fx4+"prom-1149", "2026-11-20 11:49", "", 3*time.Minute, when)
	if doc.QA[0].A != "training stalled: steps/s 8.4→0.0 at 11:49:57" || doc.QA[2].A != "not yet: steps/s still ~0 now (11:50:46)" {
		t.Errorf("QA = %+v", doc.QA)
	}
	main := section(doc, "around")
	if findingWith(main, "GPU 2 went idle at 11:49:55") == nil || findingWith(main, "127.0.0.1:8002 (rank 2) stopped answering at 11:49:55") == nil {
		t.Errorf("findings = %+v", main.Findings)
	}
}

func TestTimeInTheFutureAndLowerFirst(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", t.TempDir())
	_, _, err := Investigate(context.Background(), Options{Time: "2026-11-20 11:49", Now: time.Date(2026, 11, 20, 11, 0, 0, 0, time.UTC)})
	if err == nil || !strings.Contains(err.Error(), "in the future") {
		t.Errorf("err = %v", err)
	}
	for in, want := range map[string]string{"FAULT (app log) · rank 2": "FAULT (app log) · rank 2", "Exited with error": "exited with error", "NCCL watchdog timeout": "NCCL watchdog timeout", "GPU 3 util": "GPU 3 util"} {
		if got := lowerFirst(in); got != want {
			t.Errorf("lowerFirst(%q) = %q", in, got)
		}
	}
}

func TestJobPrefixes(t *testing.T) {
	got := jobPrefixes([]string{"crucible_last_step", "last_step"})
	if len(got) != 1 || got[0] != "crucible_" {
		t.Fatalf("got %q", got)
	}
}
