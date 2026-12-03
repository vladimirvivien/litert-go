//go:build !litertprofile

package litert

import "runtime/pprof"

// HandleProfile returns the pprof.Profile tracking unclosed native LiteRT
// handles when built with `-tags litertprofile`, or nil in default builds.
func HandleProfile() *pprof.Profile { return nil }

func trackHandle(_ any)   {}
func untrackHandle(_ any) {}
