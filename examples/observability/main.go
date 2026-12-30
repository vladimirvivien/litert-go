// Command observability showcases LiteRT runtime capability probing,
// structured delegate metrics, per-event and standalone profiling, NPU dispatch
// annotations, buffered diagnostics, and -tags litertprofile handle tracking.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "observability: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	modelPath := flag.String("model", "testdata/simple_l2_norm.tflite", "path to float32 .tflite model")
	libDir := flag.String("lib", "", "directory containing libLiteRt shared library")
	detail := flag.Int("detail", 0, "metrics collection detail level (>= 0)")
	flag.Parse()

	if *detail < 0 {
		return fmt.Errorf("-detail must be >= 0, got %d", *detail)
	}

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

	return executeObservability(ctx, dir, *modelPath, *detail)
}

func executeObservability(ctx context.Context, libDir, modelPath string, detailLevel int) error {
	eng, err := litert.Open(ctx, modelPath,
		litert.WithLibDir(libDir),
		litert.WithRuntimeOptions(litert.RuntimeOptions{
			EnableProfiling:   new(true),
			ErrorReporterMode: new(litert.ErrorReporterBuffer),
		}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		return err
	}
	defer func() { _ = eng.Close() }()

	if abi, abiErr := litert.RuntimeABIVersion(); abiErr == nil {
		fmt.Printf("LiteRT ABI: %s\n", abi)
	}
	if accels, aErr := eng.Accelerators(); aErr == nil {
		fmt.Printf("Accelerators (%d):", len(accels))
		for _, a := range accels {
			fmt.Printf(" %s;", a.String())
		}
		fmt.Println()
	}

	cm := eng.CompiledModel()
	if full, fErr := cm.FullyAccelerated(); fErr == nil {
		fmt.Printf("FullyAccelerated: %v\n", full)
	}
	if dm, dErr := cm.DelegationMetrics(); dErr == nil {
		fmt.Printf("DelegationMetrics: totalNodes=%d accelerators=%d\n", dm.TotalNodeCount, len(dm.Accelerators))
	}

	// Per-signature NPU/delegate dispatch annotation round-trip.
	const annKey = "workload"
	if sErr := eng.SetDispatchAnnotation(annKey, "observability-demo"); sErr != nil {
		return fmt.Errorf("SetDispatchAnnotation: %w", sErr)
	}
	val, ok, gErr := eng.DispatchAnnotation(annKey)
	if gErr != nil {
		return fmt.Errorf("DispatchAnnotation: %w", gErr)
	}
	fmt.Printf("DispatchAnnotation: %s=%q (present=%v)\n", annKey, val, ok)
	if rErr := eng.RemoveDispatchAnnotation(annKey); rErr != nil {
		return fmt.Errorf("RemoveDispatchAnnotation: %w", rErr)
	}

	prof, err := cm.Profiler()
	if err != nil {
		return fmt.Errorf("profiler: %w", err)
	}
	if sErr := prof.Start(); sErr != nil {
		return fmt.Errorf("prof.Start: %w", sErr)
	}
	if mErr := cm.StartMetricsCollection(detailLevel); mErr != nil {
		return fmt.Errorf("StartMetricsCollection: %w", mErr)
	}

	sig := eng.DefaultSignature()
	n, _ := sig.Inputs()[0].Type.NumElements()
	inData := make([]float32, n)
	for i := range inData {
		inData[i] = 1.0
	}
	if _, rErr := eng.Run(ctx, litert.Inputs{sig.InputNames()[0]: inData}); rErr != nil {
		return fmt.Errorf("Engine.Run: %w", rErr)
	}

	metrics, mErr := cm.StopMetricsCollection()
	if mErr != nil {
		return fmt.Errorf("StopMetricsCollection: %w", mErr)
	}
	if sErr := prof.Stop(); sErr != nil {
		return fmt.Errorf("prof.Stop: %w", sErr)
	}

	fmt.Printf("Metrics collected: %d\n", len(metrics))
	for _, m := range metrics {
		fmt.Printf("  metric: %s\n", m.String())
	}

	events, err := prof.Events()
	if err != nil {
		return fmt.Errorf("prof.Events: %w", err)
	}
	fmt.Printf("Profiler events: %d\n", len(events))
	for i := range min(len(events), 5) {
		ev := events[i]
		fmt.Printf("  event[%d]: tag=%q type=%s source=%s elapsed_us=%d\n",
			i, ev.Tag, ev.Type, ev.Source, ev.ElapsedTimeUS)
	}
	if summary, sumErr := prof.Summary(); sumErr == nil && summary != "" {
		fmt.Printf("Profiler summary:\n%s\n", summary)
	}

	// Standalone caller-owned profiler lifecycle.
	standalone, err := litert.NewProfiler(128)
	if err != nil {
		return fmt.Errorf("NewProfiler: %w", err)
	}
	defer func() { _ = standalone.Close() }()
	if sErr := standalone.SetEventSource(litert.ProfiledEventSourceLiteRT); sErr != nil {
		return fmt.Errorf("standalone.SetEventSource: %w", sErr)
	}
	_ = standalone.Start()
	_ = standalone.Stop()
	if _, sumErr := standalone.SummaryFor(cm); sumErr != nil {
		return fmt.Errorf("standalone.SummaryFor: %w", sumErr)
	}
	fmt.Println("Standalone profiler: ok")

	if errMsg, eErr := cm.Errors(); eErr == nil && errMsg != "" {
		fmt.Printf("Buffered errors: %s\n", errMsg)
		_ = cm.ClearErrors()
	}
	if hp := litert.HandleProfile(); hp != nil {
		fmt.Printf("Live native handles (litertprofile): %d\n", hp.Count())
	}
	return nil
}
