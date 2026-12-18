// Package capi provides low-level FFI symbol resolution, argument pinning,
// C struct layout codecs, and memory utilities for the LiteRT 2.5.0+ C API.
package capi

import (
	"errors"
	"fmt"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/jupiterrider/ffi"
)

// MissingSymbolError is returned when a required C entry point cannot be
// resolved in the loaded LiteRT shared library.
type MissingSymbolError struct {
	Symbol string
	Cause  error
}

// Error formats the missing symbol name and underlying lookup failure.
func (e *MissingSymbolError) Error() string {
	return fmt.Sprintf("capi: missing C symbol %q: %v", e.Symbol, e.Cause)
}

// Unwrap returns the underlying symbol-lookup error.
func (e *MissingSymbolError) Unwrap() error { return e.Cause }

// PrepFunc resolves and prepares a named C function signature for FFI invocation.
type PrepFunc func(name string, ret *ffi.Type, args ...*ffi.Type) (ffi.Fun, error)

// LazyFun resolves a single C symbol on first invocation and caches the
// prepared call interface or lookup error.
type LazyFun struct {
	name string
	ret  *ffi.Type
	args []*ffi.Type
	prep PrepFunc

	resolved atomic.Bool
	once     sync.Once
	fun      ffi.Fun
	err      error
}

// NewLazyFun declares a lazily resolved C function using prep.
func NewLazyFun(prep PrepFunc, name string, ret *ffi.Type, args ...*ffi.Type) *LazyFun {
	return &LazyFun{
		name: name,
		ret:  ret,
		args: args,
		prep: prep,
	}
}

func (l *LazyFun) resolveSlow() {
	l.once.Do(func() {
		if l.prep == nil {
			l.err = errors.New("symbol resolver not configured")
		} else {
			l.fun, l.err = l.prep(l.name, l.ret, l.args...)
		}
		l.resolved.Store(true)
	})
}

func (l *LazyFun) resolve() error {
	if !l.resolved.Load() {
		l.resolveSlow()
	}
	if l.err != nil {
		return &MissingSymbolError{Symbol: l.name, Cause: l.err}
	}
	return nil
}

// CanSyscall reports whether l resolved to a valid native entry point usable
// with CallStatusSyscall.
func (l *LazyFun) CanSyscall() bool {
	return l.SyscallAddr() != 0
}

// SyscallAddr resolves l and returns its native entry point address, or 0 if
// unavailable.
func (l *LazyFun) SyscallAddr() uintptr {
	if l == nil || l.resolve() != nil {
		return 0
	}
	return l.fun.Addr
}

// CallStatusAddr invokes a resolved pointer/integer-only LiteRtStatus-returning
// C function at addr via purego.SyscallN with zero heap allocations.
func CallStatusAddr(addr uintptr, args []uintptr) int32 {
	r1, _, _ := purego.SyscallN(addr, args...)
	return int32(r1)
}

func (l *LazyFun) validateCall(nArgs int) error {
	if err := l.resolve(); err != nil {
		return err
	}
	if l.fun.Cif == nil || l.fun.Addr == 0 {
		return &MissingSymbolError{Symbol: l.name, Cause: errors.New("resolved symbol has nil CIF or address")}
	}
	if nArgs != int(l.fun.Cif.NArgs) {
		return fmt.Errorf("capi: %s expects %d args, got %d", l.name, l.fun.Cif.NArgs, nArgs)
	}
	return nil
}

// CallErr resolves the symbol on first call and invokes it directly via ffi.Call.
// Sub-8-byte integral return values are routed through a pinned register-width
// ffi.Arg scratch word so libffi does not overrun narrower caller slots.
func (l *LazyFun) CallErr(ret unsafe.Pointer, args ...unsafe.Pointer) error {
	if err := l.validateCall(len(args)); err != nil {
		return err
	}

	if ret == nil || l.ret == nil || l.ret.Type == ffi.Void || l.ret.Size == 0 || l.ret.Size >= 8 {
		ffi.Call(l.fun.Cif, l.fun.Addr, ret, args...)
		return nil
	}

	var wide ffi.Arg
	var pin runtime.Pinner
	pin.Pin(&wide)
	ffi.Call(l.fun.Cif, l.fun.Addr, unsafe.Pointer(&wide), args...)
	pin.Unpin()
	n := int(l.ret.Size)
	copy(unsafe.Slice((*byte)(ret), n), unsafe.Slice((*byte)(unsafe.Pointer(&wide)), n))
	return nil
}

// CallStatus invokes a LiteRtStatus-returning C function and returns the int32
// status code without spilling past a 32-bit slot or boxing arguments.
func (l *LazyFun) CallStatus(pin *runtime.Pinner, args ...unsafe.Pointer) (int32, error) {
	if err := l.validateCall(len(args)); err != nil {
		return 0, err
	}
	if pin == nil {
		var localPin runtime.Pinner
		defer localPin.Unpin()
		pin = &localPin
	}
	var wide ffi.Arg
	pin.Pin(&wide)
	ffi.Call(l.fun.Cif, l.fun.Addr, unsafe.Pointer(&wide), args...)
	return int32(wide), nil
}

// CallStatusSyscall invokes a pointer/integer-only LiteRtStatus-returning C
// function directly via purego.SyscallN using a caller-owned []uintptr slice,
// avoiding per-call heap allocations on hot paths. Callers must keep any Go
// memory addresses referenced in args pinned for the duration of the call.
func (l *LazyFun) CallStatusSyscall(args []uintptr) (int32, error) {
	if err := l.resolve(); err != nil {
		return 0, err
	}
	if l.fun.Addr == 0 {
		return 0, &MissingSymbolError{Symbol: l.name, Cause: errors.New("resolved symbol has nil address")}
	}
	return CallStatusAddr(l.fun.Addr, args), nil
}

// CallVoid invokes a void-returning C function.
func (l *LazyFun) CallVoid(args ...unsafe.Pointer) error {
	return l.CallErr(nil, args...)
}

// Out pins target and a pointer slot holding its address, returning the
// pointer-to-pointer address expected for C out-parameters (T*).
func Out[T any](pin *runtime.Pinner, target *T) unsafe.Pointer {
	pin.Pin(target)
	slot := unsafe.Pointer(target)
	pin.Pin(&slot)
	return unsafe.Pointer(&slot)
}

// Ptr pins target and returns its address for passing by pointer (const T* / T*)
// when the C signature takes a pointer value directly in the slot.
func Ptr[T any](pin *runtime.Pinner, target *T) unsafe.Pointer {
	pin.Pin(target)
	return unsafe.Pointer(target)
}

// CBytes returns a NUL-terminated byte slice containing s.
func CBytes(s string) []byte {
	b := make([]byte, len(s)+1)
	copy(b, s)
	return b
}

// GoString copies a NUL-terminated C string into a Go-owned string.
func GoString(p unsafe.Pointer) string {
	if p == nil {
		return ""
	}
	var n int
	for *(*byte)(unsafe.Add(p, n)) != 0 {
		n++
	}
	return strings.Clone(unsafe.String((*byte)(p), n))
}

// GoBytes copies n bytes from C memory into a Go-owned byte slice.
func GoBytes(p unsafe.Pointer, n int) []byte {
	if p == nil || n <= 0 {
		return nil
	}
	out := make([]byte, n)
	copy(out, unsafe.Slice((*byte)(p), n))
	return out
}
