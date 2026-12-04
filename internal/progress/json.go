package progress

import (
	"encoding/json"

	"github.com/jadechip/gpudx/internal/ui"
)

// MarshalJSON leaves out a rate that is not a number (encoding/json refuses NaN).
func (a Attempt) MarshalJSON() ([]byte, error) {
	type plain Attempt
	return json.Marshal(struct {
		plain
		StepsPerSec *float64 `json:"steps_per_sec,omitempty"`
	}{plain(a), ui.FiniteNonZero(a.StepsPerSec)})
}
