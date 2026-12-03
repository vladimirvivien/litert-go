//go:build litertprofile

package litert

import "runtime/pprof"

var handleProfile = pprof.NewProfile("github.com/vladimirvivien/litert-go/pkg/litert.Handles")

// HandleProfile returns the pprof.Profile tracking unclosed native LiteRT
// handles when built with `-tags litertprofile`, or nil in default builds.
func HandleProfile() *pprof.Profile { return handleProfile }

func trackHandle(obj any) {
	if obj != nil {
		handleProfile.Add(obj, 2)
	}
}

func untrackHandle(obj any) {
	if obj != nil {
		handleProfile.Remove(obj)
	}
}
