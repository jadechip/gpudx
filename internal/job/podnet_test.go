package job

import "testing"

func TestLocalIPv4(t *testing.T) {
	trie := `Main:
  +-- 0.0.0.0/0 3 0 5
     |-- 0.0.0.0
        /0 universe UNICAST
     +-- 10.42.2.0/24 2 0 2
        |-- 10.42.2.0
           /24 link UNICAST
        |-- 10.42.2.68
           /32 host LOCAL
     +-- 127.0.0.0/8 2 0 2
        |-- 127.0.0.1
           /32 host LOCAL
`
	if got := localIPv4([]byte(trie)); got != "10.42.2.68" {
		t.Fatalf("got %q", got)
	}
	if got := localIPv4([]byte("Main:\n  |-- 127.0.0.1\n     /32 host LOCAL\n")); got != "" {
		t.Fatalf("loopback only: got %q", got)
	}
}
