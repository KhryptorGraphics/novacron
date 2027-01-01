package healing

import (
	"testing"

	"github.com/sirupsen/logrus"
)

// TestDetermineFailureTypeClassifiesReasons: the failure detectors emit
// distinct reasons; the controller classifies them instead of always
// returning unresponsive.
func TestDetermineFailureTypeClassifiesReasons(t *testing.T) {
	hc := NewDefaultHealingController(logrus.New(), nil)

	cases := map[string]struct {
		reasons []string
		want    FailureType
	}{
		"phi":         {[]string{"Phi value 12.00 exceeds threshold 8.00"}, FailureTypeUnresponsive},
		"heartbeat":   {[]string{"No recent heartbeat received"}, FailureTypeUnresponsive},
		"healthratio": {[]string{"Health ratio 40.00% below threshold 50.00%"}, FailureTypeHighError},
		"empty":       {nil, FailureTypeUnresponsive},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			if got := hc.determineFailureType(&HealthAssessment{Reasons: tc.reasons}); got != tc.want {
				t.Fatalf("got %s, want %s", got, tc.want)
			}
		})
	}
}
