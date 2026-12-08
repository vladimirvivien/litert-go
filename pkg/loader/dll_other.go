//go:build !windows

package loader

func setDllDir(string) func() { return nil }
