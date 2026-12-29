//go:build windows

package litert

// NewEventFromSyncFenceFD is unsupported on Windows because LiteRT expects a
// POSIX sync fence file descriptor.
func NewEventFromSyncFenceFD(_ *Environment, _ int, _ bool) (*Event, error) {
	return nil, &Error{
		Op:       "NewEventFromSyncFenceFD",
		Sentinel: ErrUnsupported,
		Msg:      "POSIX sync fence file descriptors are not supported on Windows",
	}
}

// SyncFenceFD is unsupported on Windows because LiteRT sync fence file
// descriptors are POSIX-only.
func (e *Event) SyncFenceFD() (int, error) {
	if !e.valid() {
		return -1, ErrClosed
	}
	return -1, &Error{
		Op:       "Event.SyncFenceFD",
		Sentinel: ErrUnsupported,
		Msg:      "POSIX sync fence file descriptors are not supported on Windows",
	}
}

// DupFD is unsupported on Windows because LiteRT sync fence file descriptors
// are POSIX-only.
func (e *Event) DupFD() (int, error) {
	if !e.valid() {
		return -1, ErrClosed
	}
	return -1, &Error{
		Op:       "Event.DupFD",
		Sentinel: ErrUnsupported,
		Msg:      "POSIX sync fence file descriptors are not supported on Windows",
	}
}
