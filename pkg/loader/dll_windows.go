//go:build windows

package loader

import (
	"syscall"
	"unsafe"
)

var (
	kernel32DLL     = syscall.NewLazyDLL("kernel32.dll")
	getDllDirectory = kernel32DLL.NewProc("GetDllDirectoryW")
	setDllDirectory = kernel32DLL.NewProc("SetDllDirectoryW")
)

func currentDllDir() (string, bool) {
	n, _, _ := getDllDirectory.Call(0, 0)
	if n == 0 {
		return "", false
	}
	buf := make([]uint16, n)
	got, _, _ := getDllDirectory.Call(uintptr(len(buf)), uintptr(unsafe.Pointer(&buf[0])))
	if got == 0 || got >= uintptr(len(buf)) {
		return "", false
	}
	return syscall.UTF16ToString(buf[:got]), true
}

func setDllDir(dir string) func() {
	if dir == "" {
		return nil
	}
	prev, hadPrev := currentDllDir()
	p, err := syscall.UTF16PtrFromString(dir)
	if err != nil {
		return nil
	}
	r, _, _ := setDllDirectory.Call(uintptr(unsafe.Pointer(p)))
	if r == 0 {
		return nil
	}
	return func() {
		if !hadPrev {
			_, _, _ = setDllDirectory.Call(0)
			return
		}
		if prevPtr, pErr := syscall.UTF16PtrFromString(prev); pErr == nil {
			_, _, _ = setDllDirectory.Call(uintptr(unsafe.Pointer(prevPtr)))
		}
	}
}
