package litert_test

import (
	"errors"
	"strings"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/litert"
)

func TestMetricAndProfilerStringFormatting(t *testing.T) {
	if got := litert.MetricNone.String(); got != "none" {
		t.Fatalf("MetricNone.String() = %q", got)
	}
	if got := litert.MetricBool.String(); got != "bool" {
		t.Fatalf("MetricBool.String() = %q", got)
	}
	if got := litert.MetricInt.String(); got != "int" {
		t.Fatalf("MetricInt.String() = %q", got)
	}
	if got := litert.MetricFloat.String(); got != "float" {
		t.Fatalf("MetricFloat.String() = %q", got)
	}
	if got := litert.MetricString.String(); got != "string" {
		t.Fatalf("MetricString.String() = %q", got)
	}
	if got := litert.MetricPtr.String(); got != "ptr" {
		t.Fatalf("MetricPtr.String() = %q", got)
	}
	if got := litert.MetricType(99).String(); !strings.Contains(got, "99") {
		t.Fatalf("unknown MetricType.String() = %q", got)
	}

	cases := []struct {
		m    litert.Metric
		want string
	}{
		{litert.Metric{Name: "empty", Type: litert.MetricNone}, "empty"},
		{litert.Metric{Name: "ok", Type: litert.MetricBool, BoolValue: true}, "ok=true"},
		{litert.Metric{Name: "nodes", Type: litert.MetricInt, IntValue: 42}, "nodes=42"},
		{litert.Metric{Name: "ms", Type: litert.MetricFloat, FloatValue: 1.25}, "ms=1.25"},
		{litert.Metric{Name: "backend", Type: litert.MetricString, StringValue: "npu"}, `backend="npu"`},
		{litert.Metric{Name: "addr", Type: litert.MetricPtr, PtrValue: 0x10}, "addr=0x10"},
	}
	for _, tc := range cases {
		if got := tc.m.String(); got != tc.want {
			t.Errorf("Metric.String() = %q, want %q", got, tc.want)
		}
	}

	if got := litert.ProfilerEventOperatorInvoke.String(); got != "operator_invoke" {
		t.Fatalf("ProfilerEventOperatorInvoke.String() = %q", got)
	}
	if got := litert.ProfilerEventDelegateProfiledOperatorInvoke.String(); got != "delegate_profiled_operator_invoke" {
		t.Fatalf("ProfilerEventDelegateProfiledOperatorInvoke.String() = %q", got)
	}
	if got := litert.ProfilerEventType(1 << 20).String(); !strings.Contains(got, "ProfilerEventType") {
		t.Fatalf("unknown ProfilerEventType.String() = %q", got)
	}

	if got := litert.ProfiledEventSourceLiteRT.String(); got != "litert" {
		t.Fatalf("ProfiledEventSourceLiteRT.String() = %q", got)
	}
	if got := litert.ProfiledEventSourceTFLiteInterpreter.String(); got != "tflite_interpreter" {
		t.Fatalf("ProfiledEventSourceTFLiteInterpreter.String() = %q", got)
	}
	if got := litert.ProfiledEventSourceTFLiteDelegate.String(); got != "tflite_delegate" {
		t.Fatalf("ProfiledEventSourceTFLiteDelegate.String() = %q", got)
	}
	if got := litert.ProfiledEventSource(99).String(); !strings.Contains(got, "99") {
		t.Fatalf("unknown ProfiledEventSource.String() = %q", got)
	}
}

func TestObservabilityNilAndValidationGuards(t *testing.T) {
	var nilCM *litert.CompiledModel
	var nilProf *litert.Profiler
	var nilEng *litert.Engine
	var nilRunner *litert.Runner

	if err := nilCM.StartMetricsCollection(0); !errors.Is(err, litert.ErrClosed) {
		t.Fatalf("nilCM.StartMetricsCollection = %v, want ErrClosed", err)
	}
	if _, err := nilCM.StopMetricsCollection(); !errors.Is(err, litert.ErrClosed) {
		t.Fatalf("nilCM.StopMetricsCollection = %v, want ErrClosed", err)
	}
	if err := nilCM.SetDispatchAnnotation(0, "k", "v"); !errors.Is(err, litert.ErrClosed) {
		t.Fatalf("nilCM.SetDispatchAnnotation = %v, want ErrClosed", err)
	}
	if _, _, err := nilCM.DispatchAnnotation(0, "k"); !errors.Is(err, litert.ErrClosed) {
		t.Fatalf("nilCM.DispatchAnnotation = %v, want ErrClosed", err)
	}
	if err := nilCM.RemoveDispatchAnnotation(0, "k"); !errors.Is(err, litert.ErrClosed) {
		t.Fatalf("nilCM.RemoveDispatchAnnotation = %v, want ErrClosed", err)
	}

	if err := nilEng.SetDispatchAnnotation("k", "v"); !errors.Is(err, litert.ErrClosed) {
		t.Fatalf("nilEng.SetDispatchAnnotation = %v, want ErrClosed", err)
	}
	if _, _, err := nilEng.DispatchAnnotation("k"); !errors.Is(err, litert.ErrClosed) {
		t.Fatalf("nilEng.DispatchAnnotation = %v, want ErrClosed", err)
	}
	if err := nilEng.RemoveDispatchAnnotation("k"); !errors.Is(err, litert.ErrClosed) {
		t.Fatalf("nilEng.RemoveDispatchAnnotation = %v, want ErrClosed", err)
	}

	if err := nilRunner.SetDispatchAnnotation("k", "v"); !errors.Is(err, litert.ErrClosed) {
		t.Fatalf("nilRunner.SetDispatchAnnotation = %v, want ErrClosed", err)
	}
	if _, _, err := nilRunner.DispatchAnnotation("k"); !errors.Is(err, litert.ErrClosed) {
		t.Fatalf("nilRunner.DispatchAnnotation = %v, want ErrClosed", err)
	}
	if err := nilRunner.RemoveDispatchAnnotation("k"); !errors.Is(err, litert.ErrClosed) {
		t.Fatalf("nilRunner.RemoveDispatchAnnotation = %v, want ErrClosed", err)
	}

	if err := nilProf.Close(); err != nil {
		t.Fatalf("nilProf.Close = %v, want nil", err)
	}
	if err := nilProf.SetEventSource(litert.ProfiledEventSourceLiteRT); !errors.Is(err, litert.ErrClosed) {
		t.Fatalf("nilProf.SetEventSource = %v, want ErrClosed", err)
	}
	if _, err := nilProf.Events(); !errors.Is(err, litert.ErrClosed) {
		t.Fatalf("nilProf.Events = %v, want ErrClosed", err)
	}
	if _, err := nilProf.SummaryFor(nilCM); !errors.Is(err, litert.ErrClosed) {
		t.Fatalf("nilProf.SummaryFor = %v, want ErrClosed", err)
	}

	if _, err := litert.NewProfiler(0); !errors.Is(err, litert.ErrInvalidArgument) {
		t.Fatalf("NewProfiler(0) = %v, want ErrInvalidArgument", err)
	}
	if _, err := litert.NewProfiler(-4); !errors.Is(err, litert.ErrInvalidArgument) {
		t.Fatalf("NewProfiler(-4) = %v, want ErrInvalidArgument", err)
	}
}
