package runx

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestHTTPGetRecordReplay(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/missing" {
			http.Error(w, "nope", http.StatusNotFound)
			return
		}
		w.Write([]byte("q=" + r.URL.Query().Get("query")))
	}))
	defer srv.Close()
	dir := t.TempDir()
	ok := srv.URL + "/api/v1/query?query=up%7Bjob%3D%22x%22%7D&time=1700000000"
	missing := srv.URL + "/missing"

	t.Setenv("GPUDX_RECORD", dir)
	body, status, err := HTTPGet(context.Background(), ok)
	if err != nil || status != 200 || string(body) != `q=up{job="x"}` {
		t.Fatalf("live: %q %d %v", body, status, err)
	}
	if _, status, err := HTTPGet(context.Background(), missing); err != nil || status != 404 {
		t.Fatalf("404: %d %v", status, err)
	}
	srv.Close()
	_, _, liveErr := HTTPGet(context.Background(), srv.URL+"/gone")
	if liveErr == nil {
		t.Fatal("closed server should fail")
	}
	os.Unsetenv("GPUDX_RECORD")

	t.Setenv("GPUDX_FIXTURES", dir)
	body, status, err = HTTPGet(context.Background(), ok)
	if err != nil || status != 200 || string(body) != `q=up{job="x"}` {
		t.Errorf("replay: %q %d %v", body, status, err)
	}
	if _, status, err := HTTPGet(context.Background(), missing); err != nil || status != 404 {
		t.Errorf("replay 404: %d %v", status, err)
	}
	if _, _, err := HTTPGet(context.Background(), srv.URL+"/gone"); err == nil || err.Error() != liveErr.Error() {
		t.Errorf("replayed error = %v, want %v", err, liveErr)
	}
	if _, _, err := HTTPGet(context.Background(), srv.URL+"/never-recorded"); err == nil || !strings.Contains(err.Error(), "no fixture") {
		t.Errorf("unrecorded = %v", err)
	}
	m, _ := filepath.Glob(filepath.Join(dir, "http", "127.0.0.1*api-v1-query_query=up*job=-x*"))
	if len(m) != 1 {
		t.Errorf("fixture names: %v", m)
	}
}

func TestHTTPFixtureNameIsBoundedAndUnique(t *testing.T) {
	a := HTTPFixtureName("http://h:9090/api/v1/query_range?query=" + strings.Repeat("x", 300) + "&start=1")
	b := HTTPFixtureName("http://h:9090/api/v1/query_range?query=" + strings.Repeat("x", 300) + "&start=2")
	if a == b || len(a) > 120 {
		t.Errorf("%s / %s", a, b)
	}
}

func TestRedactURL(t *testing.T) {
	got := redactURL("http://u:pw@h/x?token=abc&query=up")
	if strings.Contains(got, "pw") || strings.Contains(got, "abc") || !strings.Contains(got, "query=up") {
		t.Errorf("redact = %s", got)
	}
}

func TestRunFilteredRecordsOnlyFilteredOutput(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("GPUDX_RECORD", dir)
	res, err := RunFiltered(context.Background(), func(s string) string { return strings.ReplaceAll(s, "secret", "XXX") }, "echo", "my", "secret")
	if err != nil || strings.TrimSpace(res.Stdout) != "my XXX" {
		t.Fatalf("%q %v", res.Stdout, err)
	}
	b, _ := os.ReadFile(filepath.Join(dir, FixtureName("echo", []string{"my", "secret"})))
	if strings.Contains(string(b), "secret") || !strings.Contains(string(b), "XXX") {
		t.Errorf("recorded %q", b)
	}
}
