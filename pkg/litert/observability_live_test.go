package litert

import (
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/vladimirvivien/litert-go/internal/capi"
	"github.com/vladimirvivien/litert-go/pkg/loader"
)

func requireObservabilityRuntime(t *testing.T) string {
	t.Helper()
	libDir := os.Getenv(loader.EnvVar)
	if libDir == "" {
		t.Skip("set LITERT_LIB to run live observability tests")
	}
	if err := Init(libDir); err != nil {
		t.Fatalf("Init(%q): %v", libDir, err)
	}
	if prof := HandleProfile(); prof != nil {
		before := prof.Count()
		t.Cleanup(func() {
			if after := prof.Count(); after != before {
				t.Errorf("native handle leak detected: before=%d after=%d", before, after)
			}
		})
	}
	return libDir
}

func TestLiveMetricsCollectionAndRoundTrip(t *testing.T) {
	libDir := requireObservabilityRuntime(t)
	modelPath := filepath.Join("..", "..", "testdata", "simple_l2_norm.tflite")

	eng, err := Open(t.Context(), modelPath, WithLibDir(libDir))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer func() { _ = eng.Close() }()

	cm := eng.CompiledModel()
	if badErr := cm.StartMetricsCollection(-1); !errors.Is(badErr, ErrInvalidArgument) {
		t.Fatalf("StartMetricsCollection(-1) = %v, want ErrInvalidArgument", badErr)
	}
	if startErr := cm.StartMetricsCollection(0); startErr != nil {
		t.Fatalf("StartMetricsCollection(0): %v", startErr)
	}

	inName := eng.DefaultSignature().InputNames()[0]
	inData := make([]float32, 768)
	for i := range inData {
		inData[i] = 1.0
	}
	if _, runErr := eng.Run(t.Context(), Inputs{inName: inData}); runErr != nil {
		t.Fatalf("eng.Run: %v", runErr)
	}
	metrics, stopErr := cm.StopMetricsCollection()
	if stopErr != nil {
		t.Fatalf("StopMetricsCollection: %v", stopErr)
	}
	t.Logf("StopMetricsCollection returned %d metrics", len(metrics))

	// Exercise native LiteRtCreateMetrics / AppendMetric / GetNumMetrics /
	// GetMetric / DestroyMetrics across every MetricType kind.
	var pin runtime.Pinner
	defer pin.Unpin()
	var mh uintptr
	st, callErr := cm.syms.CreateMetrics.CallStatus(&pin, capi.Out(&pin, &mh))
	if cErr := statusErr("LiteRtCreateMetrics", st, callErr); cErr != nil {
		t.Fatalf("CreateMetrics: %v", cErr)
	}
	defer func() {
		var dp runtime.Pinner
		dmh := mh
		_ = cm.syms.DestroyMetrics.CallVoid(capi.Ptr(&dp, &dmh))
		dp.Unpin()
	}()

	want := []Metric{
		{Name: "m_none", Type: MetricNone},
		{Name: "m_bool", Type: MetricBool, BoolValue: true},
		{Name: "m_int", Type: MetricInt, IntValue: -12345},
		{Name: "m_float", Type: MetricFloat, FloatValue: 2.75},
		{Name: "m_str", Type: MetricString, StringValue: "webgpu"},
		{Name: "m_ptr", Type: MetricPtr, PtrValue: 0xdeadbeef},
	}
	for _, m := range want {
		if appErr := appendMetricHandle(cm.syms, mh, m); appErr != nil {
			t.Fatalf("appendMetricHandle(%s): %v", m.Name, appErr)
		}
	}

	got, readErr := readMetricsHandle(cm.syms, mh)
	if readErr != nil {
		t.Fatalf("readMetricsHandle: %v", readErr)
	}
	if len(got) != len(want) {
		t.Fatalf("readMetricsHandle len = %d, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("metric[%d] = %+v, want %+v", i, got[i], want[i])
		}
	}
}

func TestLiveProfilerEventsAndStandalone(t *testing.T) {
	libDir := requireObservabilityRuntime(t)
	modelPath := filepath.Join("..", "..", "testdata", "simple_l2_norm.tflite")

	eng, err := Open(t.Context(), modelPath,
		WithLibDir(libDir),
		WithRuntimeOptions(RuntimeOptions{EnableProfiling: new(true)}),
	)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer func() { _ = eng.Close() }()

	cm := eng.CompiledModel()
	prof, err := cm.Profiler()
	if err != nil {
		t.Fatalf("cm.Profiler: %v", err)
	}
	if startErr := prof.Start(); startErr != nil {
		t.Fatalf("prof.Start: %v", startErr)
	}

	inName := eng.DefaultSignature().InputNames()[0]
	inData := make([]float32, 768)
	for i := range inData {
		inData[i] = 2.0
	}
	if _, runErr := eng.Run(t.Context(), Inputs{inName: inData}); runErr != nil {
		t.Fatalf("eng.Run: %v", runErr)
	}
	if stopErr := prof.Stop(); stopErr != nil {
		t.Fatalf("prof.Stop: %v", stopErr)
	}

	n, err := prof.NumEvents()
	if err != nil {
		t.Fatalf("prof.NumEvents: %v", err)
	}
	if n <= 0 {
		t.Fatalf("expected captured profiler events > 0, got %d", n)
	}
	events, err := prof.Events()
	if err != nil {
		t.Fatalf("prof.Events: %v", err)
	}
	if len(events) != n {
		t.Fatalf("len(prof.Events()) = %d, want %d", len(events), n)
	}
	var hasTag bool
	for _, ev := range events {
		if ev.Tag != "" {
			hasTag = true
		}
		if ev.Source < ProfiledEventSourceLiteRT || ev.Source > ProfiledEventSourceTFLiteDelegate {
			t.Fatalf("invalid event source %d in %+v", ev.Source, ev)
		}
	}
	if !hasTag {
		t.Fatalf("expected at least one profiled event with a non-empty Tag: %+v", events)
	}

	summary, err := prof.Summary()
	if err != nil || summary == "" {
		t.Fatalf("prof.Summary() = (%q, %v), want non-empty string", summary, err)
	}
	if srcErr := prof.SetEventSource(ProfiledEventSourceTFLiteDelegate); srcErr != nil {
		t.Fatalf("prof.SetEventSource: %v", srcErr)
	}
	if badSrcErr := prof.SetEventSource(ProfiledEventSource(99)); !errors.Is(badSrcErr, ErrInvalidArgument) {
		t.Fatalf("prof.SetEventSource(99) = %v, want ErrInvalidArgument", badSrcErr)
	}
	if rstErr := prof.Reset(); rstErr != nil {
		t.Fatalf("prof.Reset: %v", rstErr)
	}
	if afterReset, rErr := prof.Events(); rErr != nil || afterReset != nil {
		t.Fatalf("prof.Events after Reset = (%+v, %v), want (nil, nil)", afterReset, rErr)
	}
	// Closing a CompiledModel-owned profiler must be a no-op.
	if closeErr := prof.Close(); closeErr != nil {
		t.Fatalf("borrowed prof.Close: %v", closeErr)
	}
	if _, numErr := prof.NumEvents(); numErr != nil {
		t.Fatalf("borrowed prof.NumEvents after Close: %v", numErr)
	}

	// Standalone caller-owned profiler.
	standalone, err := NewProfiler(128)
	if err != nil {
		t.Fatalf("NewProfiler(128): %v", err)
	}
	if sErr := standalone.Start(); sErr != nil {
		_ = standalone.Close()
		t.Fatalf("standalone.Start: %v", sErr)
	}
	if srcErr := standalone.SetEventSource(ProfiledEventSourceLiteRT); srcErr != nil {
		_ = standalone.Close()
		t.Fatalf("standalone.SetEventSource: %v", srcErr)
	}
	if sErr := standalone.Stop(); sErr != nil {
		_ = standalone.Close()
		t.Fatalf("standalone.Stop: %v", sErr)
	}
	if evs, eErr := standalone.Events(); eErr != nil || evs != nil {
		_ = standalone.Close()
		t.Fatalf("standalone.Events = (%+v, %v), want (nil, nil)", evs, eErr)
	}
	if _, sumErr := standalone.Summary(); !errors.Is(sumErr, ErrInvalidArgument) {
		_ = standalone.Close()
		t.Fatalf("standalone.Summary = %v, want ErrInvalidArgument", sumErr)
	}
	if _, sumErr := standalone.SummaryFor(cm); sumErr != nil {
		_ = standalone.Close()
		t.Fatalf("standalone.SummaryFor(cm): %v", sumErr)
	}
	if closeErr := standalone.Close(); closeErr != nil {
		t.Fatalf("standalone.Close: %v", closeErr)
	}
	if closeErr := standalone.Close(); closeErr != nil {
		t.Fatalf("standalone double Close: %v", closeErr)
	}
}

func TestLiveDispatchAnnotations(t *testing.T) {
	libDir := requireObservabilityRuntime(t)
	modelPath := filepath.Join("..", "..", "testdata", "simple_l2_norm.tflite")

	eng, err := Open(t.Context(), modelPath, WithLibDir(libDir))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer func() { _ = eng.Close() }()

	cm := eng.CompiledModel()
	if val, ok, gErr := cm.DispatchAnnotation(0, "accelerator"); gErr != nil || ok || val != "" {
		t.Fatalf("unset DispatchAnnotation = (%q, %v, %v), want (\"\", false, nil)", val, ok, gErr)
	}
	if sErr := cm.SetDispatchAnnotation(0, "accelerator", "npu"); sErr != nil {
		t.Fatalf("SetDispatchAnnotation: %v", sErr)
	}
	if val, ok, gErr := cm.DispatchAnnotation(0, "accelerator"); gErr != nil || !ok || val != "npu" {
		t.Fatalf("get DispatchAnnotation = (%q, %v, %v), want (\"npu\", true, nil)", val, ok, gErr)
	}
	if sErr := cm.SetDispatchAnnotation(0, "accelerator", "gpu"); sErr != nil {
		t.Fatalf("overwrite DispatchAnnotation: %v", sErr)
	}
	if val, ok, gErr := eng.DispatchAnnotation("accelerator", WithSignatureIndex(0)); gErr != nil || !ok || val != "gpu" {
		t.Fatalf("eng.DispatchAnnotation = (%q, %v, %v), want (\"gpu\", true, nil)", val, ok, gErr)
	}
	if rErr := cm.RemoveDispatchAnnotation(0, "accelerator"); rErr != nil {
		t.Fatalf("RemoveDispatchAnnotation: %v", rErr)
	}
	if val, ok, gErr := cm.DispatchAnnotation(0, "accelerator"); gErr != nil || ok || val != "" {
		t.Fatalf("removed DispatchAnnotation = (%q, %v, %v), want (\"\", false, nil)", val, ok, gErr)
	}
	if rErr := cm.RemoveDispatchAnnotation(0, "missing"); rErr != nil {
		t.Fatalf("RemoveDispatchAnnotation(missing): %v", rErr)
	}
	if sErr := cm.SetDispatchAnnotation(99, "k", "v"); sErr == nil {
		t.Fatal("SetDispatchAnnotation(99) succeeded, want error")
	}

	if sErr := eng.SetDispatchAnnotation("precision", "fp16"); sErr != nil {
		t.Fatalf("eng.SetDispatchAnnotation: %v", sErr)
	}
	if val, ok, gErr := eng.DispatchAnnotation("precision"); gErr != nil || !ok || val != "fp16" {
		t.Fatalf("eng.DispatchAnnotation = (%q, %v, %v), want (\"fp16\", true, nil)", val, ok, gErr)
	}
	if rErr := eng.RemoveDispatchAnnotation("precision"); rErr != nil {
		t.Fatalf("eng.RemoveDispatchAnnotation: %v", rErr)
	}

	runner, err := eng.NewRunner()
	if err != nil {
		t.Fatalf("eng.NewRunner: %v", err)
	}
	defer func() { _ = runner.Close() }()
	if sErr := runner.SetDispatchAnnotation("priority", "high"); sErr != nil {
		t.Fatalf("runner.SetDispatchAnnotation: %v", sErr)
	}
	if val, ok, gErr := runner.DispatchAnnotation("priority"); gErr != nil || !ok || val != "high" {
		t.Fatalf("runner.DispatchAnnotation = (%q, %v, %v), want (\"high\", true, nil)", val, ok, gErr)
	}
	if rErr := runner.RemoveDispatchAnnotation("priority"); rErr != nil {
		t.Fatalf("runner.RemoveDispatchAnnotation: %v", rErr)
	}
}
