package logs

import (
	"strings"
	"testing"
	"time"
)

// Crucible's structured log (CRUCIBLE_LOG_FORMAT=json) as torchrun --tee writes it to
// stdout.log: one JSON record per line, PPO updates as steps ("update=20"), a resume.
const crucibleJSON = `{"ts": "2026-11-25T07:47:02.469Z", "level": "info", "run": "demo-main", "attempt": "1", "rank": 0, "msg": "world=1 rank=0 local_rank=0 node=node-1"}
{"ts": "2026-11-25T07:47:04.100Z", "level": "info", "run": "demo-main", "attempt": "1", "rank": 0, "msg": "resumed from checkpoint latest.pth at update 300 (world step 157286400)"}
{"ts": "2026-11-25T07:47:06.758Z", "level": "info", "run": "demo-main", "attempt": "1", "rank": 0, "msg": "update=310 world_steps=1.625e+08 sps=3.34e+05 v_loss=0.6758", "event": "update", "update": 310, "sps": 334039.2}
{"ts": "2026-11-25T07:47:22.901Z", "level": "info", "run": "demo-main", "attempt": "1", "rank": 0, "msg": "update=320 world_steps=1.678e+08 sps=3.34e+05 v_loss=0.5848", "event": "update", "update": 320, "sps": 334039.2}
`

func TestJSONLines(t *testing.T) {
	l, err := Parse("stdout.log", strings.NewReader(crucibleJSON))
	if err != nil {
		t.Fatal(err)
	}
	ln := l.Lines[3]
	want := time.Date(2026, 11, 25, 7, 47, 22, 901e6, time.UTC)
	if !ln.Exact || !ln.Time.Equal(want) || ln.Rank != 0 || ln.Level != 'I' || !strings.HasPrefix(ln.Msg, "update=320") {
		t.Fatalf("line 4: exact=%v time=%v rank=%d level=%q msg=%q", ln.Exact, ln.Time, ln.Rank, ln.Level, ln.Msg)
	}
	d := Detect(l)
	if len(d.Steps) != 2 || d.Steps[1].Step != 320 || !d.Steps[1].Time.Equal(want) {
		t.Fatalf("steps: %+v", d.Steps)
	}
	var resumed *Event
	for i := range d.Events {
		if d.Events[i].Kind == KindResume {
			resumed = &d.Events[i]
		}
	}
	if resumed == nil || resumed.Step == nil || *resumed.Step != 300 {
		t.Fatalf("resume event: %+v", resumed)
	}
}

func TestJSONLineVariants(t *testing.T) {
	for _, c := range []struct {
		line  string
		ok    bool
		level byte
		rank  int
		msg   string
		unix  int64
	}{
		{`{"time": "2026-11-25 07:00:00,123", "levelname": "ERROR", "RANK": "3", "message": "boom"}`, true, 'E', 3, "boom", 1795590000},
		{`{"timestamp": 1795590000.5, "severity": "warning", "msg": "slow"}`, true, 'W', -1, "slow", 1795590000},
		{`{not json`, false, 0, -1, "", 0},
	} {
		j, ok := parseJSONLine(c.line)
		if ok != c.ok || j.level != c.level || j.rank != c.rank || j.msg != c.msg || (c.unix != 0 && j.time.Unix() != c.unix) {
			t.Errorf("%s: ok=%v level=%q rank=%d msg=%q time=%v", c.line, ok, j.level, j.rank, j.msg, j.time)
		}
	}
}
