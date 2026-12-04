package prom

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func fakeProm(t *testing.T) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query()
		switch r.URL.Path {
		case "/api/v1/status/buildinfo":
			w.Write([]byte(`{"status":"success","data":{"version":"3.0.0"}}`))
		case "/api/v1/query":
			switch q.Get("query") {
			case "up[60s]":
				w.Write([]byte(`{"status":"success","data":{"resultType":"matrix","result":[
				 {"metric":{"__name__":"up","instance":"127.0.0.1:8002"},"values":[[1763623600,"1"],[1763623605.5,"0"],[1763623610,"1"]]},
				 {"metric":{"__name__":"up","instance":"127.0.0.1:8000"},"values":[[1763623600,"1"]]}]}}`))
			case "scalar(1)":
				w.Write([]byte(`{"status":"success","data":{"resultType":"scalar","result":[1763623600,"1"]}}`))
			default:
				w.WriteHeader(400)
				w.Write([]byte(`{"status":"error","errorType":"bad_data","error":"parse error"}`))
			}
		case "/api/v1/query_range":
			if q.Get("step") != "5" || q.Get("start") != "1763623600" {
				t.Errorf("range params %v", q)
			}
			w.Write([]byte(`{"status":"success","data":{"resultType":"matrix","result":[{"metric":{"gpu":"10"},"values":[[1763623600,"NaN"]]},{"metric":{"gpu":"9"},"values":[[1763623600,"5"]]}]}}`))
		case "/api/v1/label/__name__/values":
			w.Write([]byte(`{"status":"success","data":["up","DCGM_FI_DEV_GPU_UTIL"]}`))
		default:
			http.NotFound(w, r)
		}
	}))
}

func TestClient(t *testing.T) {
	srv := fakeProm(t)
	defer srv.Close()
	ctx := context.Background()
	c, err := Discover(ctx, srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	at := time.Unix(1763623610, 0)
	ss, err := c.Raw(ctx, "up", at.Add(-time.Minute), at)
	if err != nil || len(ss) != 2 {
		t.Fatalf("raw: %v %+v", err, ss)
	}
	if ss[0].Labels["instance"] != "127.0.0.1:8000" || len(ss[1].Samples) != 3 || ss[1].Samples[1].V != 0 ||
		ss[1].Samples[1].T.Sub(ss[1].Samples[0].T) != 5500*time.Millisecond {
		t.Errorf("raw = %+v", ss)
	}
	if _, err := c.Query(ctx, "bad(", at); err == nil || !strings.Contains(err.Error(), "parse error") {
		t.Errorf("bad query err = %v", err)
	}
	if s, err := c.Query(ctx, "scalar(1)", at); err != nil || len(s) != 1 || s[0].Samples[0].V != 1 {
		t.Errorf("scalar = %+v %v", s, err)
	}
	rs, err := c.QueryRange(ctx, "x", time.Unix(1763623600, 0), at, 5*time.Second)
	if err != nil || len(rs) != 2 || rs[0].Labels["gpu"] != "9" {
		t.Errorf("range = %+v %v (want numeric label order)", rs, err)
	}
	names, err := c.LabelValues(ctx, "__name__", time.Time{}, time.Time{})
	if err != nil || len(names) != 2 || names[0] != "DCGM_FI_DEV_GPU_UTIL" {
		t.Errorf("names = %v %v", names, err)
	}
}

func TestDiscover(t *testing.T) {
	t.Setenv(EnvURL, "")
	if _, err := Discover(context.Background(), "127.0.0.1:1"); err == nil || !strings.Contains(err.Error(), "not reachable") {
		t.Errorf("explicit unreachable: %v", err)
	}
	srv := httptest.NewServer(http.NotFoundHandler())
	defer srv.Close()
	if _, err := Discover(context.Background(), srv.URL); err == nil || !strings.Contains(err.Error(), "does not look like Prometheus") {
		t.Errorf("not prometheus: %v", err)
	}
}

func TestRateHandlesResets(t *testing.T) {
	t0 := time.Unix(0, 0)
	ss := []Sample{{t0, 100}, {t0.Add(5 * time.Second), 150}, {t0.Add(10 * time.Second), 20}}
	r := Rate(ss)
	if len(r) != 2 || r[0].V != 10 || r[1].V != 4 {
		t.Errorf("rate = %+v", r)
	}
	if !Matches("trainer_samples_total", "*_total") || Matches("x_total_y", "*_total") || !Matches("a_last_step_b", "*_last_step*") {
		t.Error("Matches")
	}
}
