package hang

import (
	"encoding/json"

	"github.com/jadechip/gpudx/internal/ui"
)

// MarshalJSON writes unknown readings as null (encoding/json refuses NaN).
func (g GPUState) MarshalJSON() ([]byte, error) {
	type plain GPUState
	return json.Marshal(struct {
		plain
		UtilPct *float64 `json:"util_pct"`
		PowerW  *float64 `json:"power_w"`
		LimitW  *float64 `json:"power_limit_w"`
	}{plain(g), ui.Finite(g.UtilPct), ui.Finite(g.PowerW), ui.Finite(g.LimitW)})
}

// MarshalJSON leaves out an unknown CPU use (encoding/json refuses NaN).
func (s RankSig) MarshalJSON() ([]byte, error) {
	type plain RankSig
	return json.Marshal(struct {
		plain
		CPU *float64 `json:"cpu_pct,omitempty"`
	}{plain(s), ui.FiniteNonZero(s.CPU)})
}
