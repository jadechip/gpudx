package reportcmd

import (
	"bytes"
	"context"
	"encoding/json"
	"strings"
	"testing"
)

func TestBuildFromFixtures(t *testing.T) {
	t.Setenv("GPUDX_FIXTURES", "../../testdata/vast-a100x4/idle")
	d := Build(context.Background(), Options{})
	ids := map[string]bool{}
	for _, s := range d.Sections {
		ids[s.ID] = true
	}
	for _, want := range []string{"gpus", "health", "setup"} {
		if !ids[want] {
			t.Errorf("missing section %q (have %v)", want, ids)
		}
	}
	if len(d.QA) == 0 || d.QA[0].Q != "Healthy?" {
		t.Errorf("QA = %+v", d.QA)
	}
	if !strings.Contains(d.Subtitle, "4× A100-PCIE-40GB") {
		t.Errorf("subtitle = %q", d.Subtitle)
	}
	// Health findings for GPUs failing the same way are grouped into one line.
	n := 0
	for _, f := range d.Findings() {
		if f.Area == "health" && strings.HasPrefix(f.Title, "GPU ") && !strings.Contains(f.Title, "healthy") {
			n++
			if len([]rune(f.Title)) > 200 {
				t.Errorf("health title not clipped: %d runes", len([]rune(f.Title)))
			}
		}
	}
	if n > 1 {
		t.Errorf("expected identical health failures grouped, got %d findings", n)
	}
	for _, f := range []string{"md", "html", "json"} {
		var b bytes.Buffer
		if err := d.Render(f, &b); err != nil {
			t.Fatal(err)
		}
		if f == "json" {
			var v struct {
				Sections []struct{ ID string } `json:"sections"`
			}
			if err := json.Unmarshal(b.Bytes(), &v); err != nil || len(v.Sections) < 3 {
				t.Errorf("json: %v %+v", err, v)
			}
		}
	}
}

func TestClip(t *testing.T) {
	if got := clip("abcdef", 4); got != "abc…" {
		t.Errorf("clip = %q", got)
	}
	if got := clip("abc", 4); got != "abc" {
		t.Errorf("clip = %q", got)
	}
}
