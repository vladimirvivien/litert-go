//go:build litertprofile

package litert

import (
	"errors"
	"testing"

	"github.com/ebitengine/purego"
	"github.com/jupiterrider/ffi"

	"github.com/vladimirvivien/litert-go/internal/capi"
)

func TestHandleProfileTracksLifecycle(t *testing.T) {
	prof := HandleProfile()
	if prof == nil {
		t.Fatal("expected non-nil HandleProfile under -tags litertprofile")
	}
	before := prof.Count()

	createOptsCB := purego.NewCallback(func(out *uintptr) uintptr {
		*out = 0x5678
		return 0
	})
	okCB := purego.NewCallback(func(_ uintptr, _ uintptr) uintptr { return 0 })
	destroyOptsCB := purego.NewCallback(func(_ uintptr) uintptr { return 0 })

	syms := capi.NewSymbols(func(name string, ret *ffi.Type, args ...*ffi.Type) (ffi.Fun, error) {
		var cif ffi.Cif
		if st := ffi.PrepCif(&cif, ffi.DefaultAbi, uint32(len(args)), ret, args...); st != ffi.OK {
			return ffi.Fun{}, errors.New("PrepCif failed")
		}
		switch name {
		case "LiteRtCreateOptions":
			return ffi.Fun{Addr: createOptsCB, Cif: &cif}, nil
		case "LiteRtSetOptionsHardwareAccelerators":
			return ffi.Fun{Addr: okCB, Cif: &cif}, nil
		case "LiteRtDestroyOptions":
			return ffi.Fun{Addr: destroyOptsCB, Cif: &cif}, nil
		default:
			return ffi.Fun{}, errors.New("not stubbed")
		}
	})

	opts, err := newOptionsWithSymbols(syms, AccelCPU)
	if err != nil {
		t.Fatalf("newOptionsWithSymbols: %v", err)
	}
	if prof.Count() != before+1 {
		_ = opts.Close()
		t.Fatalf("HandleProfile().Count() = %d after create, want %d", prof.Count(), before+1)
	}
	if err = opts.Close(); err != nil {
		t.Fatalf("opts.Close: %v", err)
	}
	if prof.Count() != before {
		t.Fatalf("HandleProfile().Count() = %d after Close, want %d", prof.Count(), before)
	}
}
