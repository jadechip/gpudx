package ui

import (
	"strings"
	"testing"
)

func TestRanks(t *testing.T) {
	cases := map[string][]int{"-": nil, "3": {3}, "0,2-5,9": {9, 2, 3, 4, 5, 0, 3}, "0-2047": seq(2048)}
	for want, in := range cases {
		if got := Ranks(in); got != want {
			t.Errorf("Ranks(%v) = %q, want %q", in, got, want)
		}
	}
}

func seq(n int) []int {
	s := make([]int, n)
	for i := range s {
		s[i] = i
	}
	return s
}

func TestTableLayouts(t *testing.T) {
	Init(true)
	small := NewTable("A", "B").Row("1", "2").Row("3", "4").String()
	if strings.Count(small, "├") != 2 { // header line + one row separator
		t.Fatalf("small tables should be a full grid:\n%s", small)
	}
	big := NewTable("A")
	for i := 0; i < GridMaxRows+1; i++ {
		big.Row("x")
	}
	if strings.Count(big.String(), "├") != 1 {
		t.Fatalf("big tables should be compact")
	}
}

func TestBarAndShort(t *testing.T) {
	Init(true)
	if b := Bar(50, 100, 8, Unknown); !strings.HasPrefix(b, "████") {
		t.Fatalf("bar = %q", b)
	}
	if Short("GPU-6161e0f3-67ae-555b-f069-dbe4b0f787e2") != "GPU-6161e0f3" {
		t.Fatal("Short")
	}
}
