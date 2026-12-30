// Command model-chain demonstrates two-stage model chaining over a shared
// Environment and Model without intermediate host readback, hardware buffer
// inspection, caller-managed event checks, CloneTo, and CopyBuffer.
package main

import (
	"context"
	"flag"
	"fmt"
	"math"
	"os"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "model-chain: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	modelPath := flag.String("model", "testdata/simple_add_dynamic_shape.tflite", "path to dynamic-shape add .tflite model")
	libDir := flag.String("lib", "", "directory containing libLiteRt shared library")
	useGPU := flag.Bool("gpu", false, "request GPU delegation (falls back to CPU if unavailable)")
	flag.Parse()

	ctx := context.Background()
	dir := *libDir
	if dir == "" {
		dir = os.Getenv(loader.EnvVar)
	}
	if dir == "" {
		var fetchErr error
		dir, fetchErr = libfetch.Fetch(ctx, libfetch.LatestVersion)
		if fetchErr != nil {
			return fetchErr
		}
	}

	res, err := executeChain(ctx, dir, *modelPath, *useGPU)
	if err != nil {
		return err
	}

	fmt.Printf("Accelerator: %s (fallback=%v)\n", res.accel, res.fellBack)
	fmt.Printf("Intermediate buffer: type=%s offset=%d\n", res.midType, res.midOffset)
	if res.hostAddr != 0 {
		fmt.Printf("Intermediate host address: %#x\n", res.hostAddr)
	}
	if res.webgpuHandle != 0 {
		fmt.Printf("Intermediate WebGPU handle: %#x\n", res.webgpuHandle)
	}
	fmt.Printf("Managed event probe: %s\n", res.managedEventStatus)
	fmt.Printf("RunAsync: asyncA=%v asyncB=%v hasOutputEvent=%v\n", res.asyncA, res.asyncB, res.hasOutEvent)
	fmt.Printf("Chained output (stageA + bias): %v\n", res.output)
	fmt.Printf("CopyBuffer verified: len=%d\n", len(res.output))
	return nil
}

type chainResult struct {
	accel              litert.Accelerator
	fellBack           bool
	midType            litert.BufferType
	midOffset          uint64
	hostAddr           uintptr
	webgpuHandle       uintptr
	managedEventStatus string
	asyncA             bool
	asyncB             bool
	hasOutEvent        bool
	output             []float32
}

func executeChain(ctx context.Context, libDir, modelPath string, wantGPU bool) (chainResult, error) {
	if err := litert.Init(libDir); err != nil {
		return chainResult{}, err
	}

	env, err := litert.NewEnvironment(
		litert.EnvIntOption(litert.EnvMinLoggerSeverity, int64(litert.LogWarning)),
	)
	if err != nil {
		return chainResult{}, err
	}
	defer func() { _ = env.Close() }()

	model, err := litert.OpenModelFromFile(env, modelPath)
	if err != nil {
		return chainResult{}, err
	}
	defer func() { _ = model.Close() }()

	res := chainResult{accel: litert.AccelCPU}
	if wantGPU {
		res.accel = litert.AccelGPU
	}

	stageA, stageB, fellBack, err := compilePair(env, model, res.accel)
	if err != nil {
		return chainResult{}, err
	}
	if fellBack {
		res.accel = litert.AccelCPU
		res.fellBack = true
	}
	defer func() {
		_ = stageB.Close()
		_ = stageA.Close()
	}()

	dims := tensor.Shape{2, 2}
	for i := range 2 {
		if rErr := stageA.ResizeInputNonStrict(0, i, dims); rErr != nil {
			return chainResult{}, rErr
		}
		if rErr := stageB.ResizeInputNonStrict(0, i, dims); rErr != nil {
			return chainResult{}, rErr
		}
	}
	if _, lErr := stageA.OutputLayouts(0, true); lErr != nil {
		return chainResult{}, lErr
	}
	if _, lErr := stageB.OutputLayouts(0, true); lErr != nil {
		return chainResult{}, lErr
	}

	inA, err := stageA.CreateInputBuffers(0)
	if err != nil {
		return chainResult{}, err
	}
	defer closeBufs(inA)

	// midBufs[0] serves directly as Stage A output and Stage B input[0].
	midBufs, err := stageA.CreateOutputBuffers(0)
	if err != nil {
		return chainResult{}, err
	}
	defer closeBufs(midBufs)

	bias, err := stageB.CreateInputBuffer(0, 1)
	if err != nil {
		return chainResult{}, err
	}
	defer func() { _ = bias.Close() }()

	outB, err := stageB.CreateOutputBuffers(0)
	if err != nil {
		return chainResult{}, err
	}
	defer closeBufs(outB)

	if wErr := inA[0].WriteSlice([]float32{1, 2, 3, 4}); wErr != nil {
		return chainResult{}, wErr
	}
	if wErr := inA[1].WriteSlice([]float32{10, 20, 30, 40}); wErr != nil {
		return chainResult{}, wErr
	}
	if wErr := bias.WriteSlice([]float32{100, 100, 100, 100}); wErr != nil {
		return chainResult{}, wErr
	}

	// Inspect intermediate buffer storage metadata and native handles.
	midType, tErr := midBufs[0].Type()
	if tErr != nil {
		return chainResult{}, tErr
	}
	res.midType = midType
	if off, oErr := midBufs[0].Offset(); oErr == nil {
		res.midOffset = off
	}
	switch midType {
	case litert.BufferHostMemory:
		if addr, aErr := midBufs[0].HostMemoryAddr(); aErr == nil {
			res.hostAddr = addr
		}
	case litert.BufferWebGPUBuffer, litert.BufferWebGPUBufferFP16, litert.BufferWebGPUPacked:
		if h, hErr := midBufs[0].WebGPUBuffer(); hErr == nil {
			res.webgpuHandle = h
		}
	}

	// Probe caller-managed event creation and ownership safety.
	ev, evErr := litert.NewManagedEvent(env, litert.EventTypeSyncFenceFD)
	if evErr != nil {
		res.managedEventStatus = fmt.Sprintf("unavailable (%v)", evErr)
	} else {
		typ, _ := ev.Type()
		res.managedEventStatus = fmt.Sprintf("created type=%s owned=%v", typ, ev.Owned())
		_ = ev.Close()
	}

	asyncA, err := stageA.RunAsync(ctx, 0, inA, midBufs)
	if err != nil {
		return chainResult{}, fmt.Errorf("stageA.RunAsync: %w", err)
	}
	asyncB, err := stageB.RunAsync(ctx, 0, []*litert.TensorBuffer{midBufs[0], bias}, outB)
	if err != nil {
		return chainResult{}, fmt.Errorf("stageB.RunAsync: %w", err)
	}
	res.asyncA = asyncA
	res.asyncB = asyncB

	hasEv, _ := outB[0].HasEvent()
	res.hasOutEvent = hasEv
	if asyncA || asyncB {
		if wErr := outB[0].Wait(-1); wErr != nil {
			return chainResult{}, wErr
		}
		if bEv, bErr := outB[0].Event(); bErr == nil && bEv != nil {
			// Borrowed event Close() is a safe no-op.
			_ = bEv.Close()
		}
	}

	// Explicit device -> host transfer via CloneTo, plus zero-intermediate CopyBuffer.
	hostOut, err := outB[0].CloneTo(env, litert.BufferHostMemory)
	if err != nil {
		return chainResult{}, fmt.Errorf("CloneTo: %w", err)
	}
	defer func() { _ = hostOut.Close() }()

	hostCopy, err := litert.NewManagedBuffer(env, litert.BufferHostMemory, tensorTypeOf(hostOut), mustSize(hostOut))
	if err != nil {
		return chainResult{}, err
	}
	defer func() { _ = hostCopy.Close() }()

	if cErr := litert.CopyBuffer(hostCopy, hostOut); cErr != nil {
		return chainResult{}, fmt.Errorf("CopyBuffer: %w", cErr)
	}

	got, err := hostCopy.ReadSlice[float32]()
	if err != nil {
		return chainResult{}, err
	}
	want := []float32{111, 122, 133, 144}
	if len(got) != len(want) {
		return chainResult{}, fmt.Errorf("output length %d != %d", len(got), len(want))
	}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-4 {
			return chainResult{}, fmt.Errorf("output[%d] = %v, want %v", i, got[i], want[i])
		}
	}
	res.output = got
	return res, nil
}

func compilePair(env *litert.Environment, model *litert.Model, accel litert.Accelerator) (*litert.CompiledModel, *litert.CompiledModel, bool, error) {
	opts, err := litert.NewOptions(accel)
	if err != nil {
		return nil, nil, false, err
	}
	stageA, errA := litert.Compile(env, model, opts)
	if errA != nil {
		_ = opts.Close()
		if accel&litert.AccelGPU != 0 {
			cpuA, cpuB, _, fbErr := compilePair(env, model, litert.AccelCPU)
			return cpuA, cpuB, true, fbErr
		}
		return nil, nil, false, errA
	}
	stageB, errB := litert.Compile(env, model, opts)
	_ = opts.Close()
	if errB != nil {
		_ = stageA.Close()
		return nil, nil, false, errB
	}
	return stageA, stageB, false, nil
}

func tensorTypeOf(b *litert.TensorBuffer) litert.TensorType {
	tt, _ := b.TensorType()
	return tt
}

func mustSize(b *litert.TensorBuffer) uint64 {
	sz, _ := b.Size()
	return sz
}

func closeBufs(bufs []*litert.TensorBuffer) {
	for _, b := range bufs {
		_ = b.Close()
	}
}
