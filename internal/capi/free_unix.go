//go:build !windows

package capi

import (
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/jupiterrider/ffi"
)

var (
	freeOnce sync.Once
	freeAddr uintptr
)

func initFree() {
	if addr, err := purego.Dlsym(purego.RTLD_DEFAULT, "free"); err == nil && addr != 0 {
		freeAddr = addr
		return
	}
	candidates := []string{
		"libc.so.6",
		"libc.musl-x86_64.so.1",
		"libc.musl-aarch64.so.1",
		"libSystem.B.dylib",
		"/usr/lib/libSystem.B.dylib",
		"libc.so.7",
		"libc.so",
	}
	if runtime.GOOS == "darwin" {
		candidates = []string{"/usr/lib/libSystem.B.dylib", "libSystem.B.dylib"}
	}
	for _, libName := range candidates {
		lib, err := ffi.Load(libName)
		if err != nil {
			continue
		}
		addr, err := lib.Get("free")
		if err == nil && addr != 0 {
			freeAddr = addr
			return
		}
		_ = lib.Close()
	}
}

// Free releases C heap memory allocated by LiteRT C APIs on Unix platforms.
func Free(p unsafe.Pointer) {
	if p == nil {
		return
	}
	freeOnce.Do(initFree)
	if freeAddr == 0 {
		return
	}
	_, _, _ = purego.SyscallN(freeAddr, uintptr(p))
}
