package litert

import (
	"errors"
	"strings"
	"testing"
)

func TestQualcommOptionsTOML(t *testing.T) {
	empty, err := (QualcommOptions{}).ToTOML()
	if err != nil || empty != "" {
		t.Fatalf("empty ToTOML() = (%q, %v), want (\"\", nil)", empty, err)
	}

	opts := QualcommOptions{
		LogLevel:                        new(QualcommLogVerbose),
		Profiling:                       new(QualcommProfilingOptrace),
		UseInt64BiasAsInt32:             new(true),
		Backend:                         new(QualcommBackendHTP),
		EnableWeightSharing:             new(true),
		EnableJustInTime:                new(false),
		OpNameFormat:                    new(QualcommOpNameFormatDetailed),
		UseConvHMX:                      new(true),
		UseFoldReLU:                     new(false),
		HTPDLBC:                         new(true),
		HTPDLBCWeights:                  new(true),
		HTPPPoint:                       new(int32(3)),
		HTPWeightSharingChannelTileSize: new(int32(64)),
		HTPPerformanceMode:              new(QualcommHTPPerformanceBurst),
		DSPPerformanceMode:              new(QualcommDSPPerformanceBalanced),
		HTPPerfCtrlMode:                 new(QualcommPerfCtrlAuto),
		HTPPDSession:                    new(QualcommPDAdaptive),
		DSPPerfCtrlMode:                 new(QualcommPerfCtrlManual),
		DSPPDSession:                    new(QualcommPDSigned),
		DSPEncoding:                     new(QualcommDSPEncodingDynamic),
		DumpTensorIDs:                   []int32{1, 42, -3},
		TensorDumpDir:                   "/data/dumps",
		IRJsonDir:                       "/data/ir",
		DLCDir:                          "/data/dlc",
		GraphTransform:                  "fuse_ops",
		VTCMSize:                        new(uint32(8)),
		HTPDeviceID:                     new(uint32(1)),
		HTPContextInitAcceleration:      new(true),
		NumHVXThreads:                   new(uint32(4)),
		HTPFileReadMemoryBudgetMB:       new(uint32(512)),
		OptimizationLevel:               new(QualcommOptimizeForInferenceO3),
		GraphPriority:                   new(QualcommGraphPriorityHigh),
		SaverOutputDir:                  "/data/saver",
		SchematicDir:                    "/data/schematic",
		GraphIOTensorMemType:            new(QualcommGraphIOTensorMemHandle),
		CustomOpPackage: &QualcommCustomOpPackage{
			Name:                "custom_pkg",
			InterfaceProvider:   "CustomInterfaceProvider",
			CompilePackagePath:  `C:\qnn\libCustom.dll`,
			DispatchPackagePath: "/usr/lib/libCustom.so",
			Target:              "HTP",
		},
		LPAITarget:           new(QualcommLPAITargetADSP),
		LPAIFPS:              new(uint32(30)),
		LPAIFTRTRatio:        new(uint32(10)),
		LPAIClientPerfType:   new(QualcommLPAIClientPerfRealTime),
		LPAICoreAffinityType: new(QualcommLPAICoreAffinityHard),
		LPAICoreSelection:    new(uint32(2)),
		LPAIPrepareConfig:    "/data/lpai.json",
		QNNLibDir:            "/opt/qnn/lib",
		DSPSkelDir:           "/opt/qnn/skel",
	}

	got, err := opts.ToTOML()
	if err != nil {
		t.Fatalf("ToTOML: %v", err)
	}
	for _, want := range []string{
		`log_level = 4`,
		`profiling = 4`,
		`use_int64_bias_as_int32 = true`,
		`qnn_backend = 2`,
		`enable_weight_sharing = true`,
		`enable_just_in_time = false`,
		`op_name_format = 1`,
		`use_conv_hmx = true`,
		`use_fold_relu = false`,
		`htp_dlbc = true`,
		`htp_dlbc_weights = true`,
		`htp_p_point = 3`,
		`htp_weight_sharing_channel_tile_size = 64`,
		`htp_performance_mode = 2`,
		`dsp_performance_mode = 8`,
		`htp_perf_ctrl_mode = 1`,
		`htp_pd_session = 2`,
		`dsp_perf_ctrl_mode = 0`,
		`dsp_pd_session = 1`,
		`dsp_encoding = 1`,
		`dump_tensor_ids = ["1", "42", "-3"]`,
		`tensor_dump_dir = "/data/dumps"`,
		`ir_json_dir = "/data/ir"`,
		`dlc_dir = "/data/dlc"`,
		`graph_transform = "fuse_ops"`,
		`vtcm_size = 8`,
		`htp_device_id = 1`,
		`htp_context_init_acceleration = true`,
		`num_hvx_threads = 4`,
		`htp_file_read_memory_budget_mb = 512`,
		`optimization_level = 2`,
		`graph_priority = 4`,
		`saver_output_dir = "/data/saver"`,
		`schematic_dir = "/data/schematic"`,
		`graph_io_tensor_mem_type = 1`,
		`custom_op_package = "name:custom_pkg;interface_provider:CustomInterfaceProvider;compile_package_path:C:\qnn\libCustom.dll;dispatch_package_path:/usr/lib/libCustom.so;target:HTP;"`,
		`lpai_target = 2`,
		`lpai_fps = 30`,
		`lpai_ftrt_ratio = 10`,
		`lpai_client_perf_type = 1`,
		`lpai_core_affinity_type = 2`,
		`lpai_core_selection = 2`,
		`lpai_prepare_config = "/data/lpai.json"`,
		`qnn_lib_dir = "/opt/qnn/lib"`,
		`dsp_skel_dir = "/opt/qnn/skel"`,
	} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in TOML:\n%s", want, got)
		}
	}

	cloned := opts.clone()
	opts.DumpTensorIDs[0] = 999
	opts.CustomOpPackage.Name = "mutated"
	*opts.VTCMSize = 123
	if cloned.DumpTensorIDs[0] != 1 || cloned.CustomOpPackage.Name != "custom_pkg" || *cloned.VTCMSize != 8 {
		t.Fatalf("clone did not isolate fields: %+v", cloned)
	}
}

func TestQualcommOptionsValidation(t *testing.T) {
	tests := []struct {
		name string
		opts QualcommOptions
	}{
		{"log level high", QualcommOptions{LogLevel: new(QualcommLogLevel(6))}},
		{"profiling low", QualcommOptions{Profiling: new(QualcommProfiling(-1))}},
		{"backend high", QualcommOptions{Backend: new(QualcommBackend(6))}},
		{"op name format high", QualcommOptions{OpNameFormat: new(QualcommOpNameFormat(2))}},
		{"htp perf high", QualcommOptions{HTPPerformanceMode: new(QualcommHTPPerformanceMode(10))}},
		{"dsp perf high", QualcommOptions{DSPPerformanceMode: new(QualcommDSPPerformanceMode(9))}},
		{"htp ctrl high", QualcommOptions{HTPPerfCtrlMode: new(QualcommPerfCtrlMode(2))}},
		{"htp pd high", QualcommOptions{HTPPDSession: new(QualcommPDSession(3))}},
		{"dsp ctrl low", QualcommOptions{DSPPerfCtrlMode: new(QualcommPerfCtrlMode(-1))}},
		{"dsp pd high", QualcommOptions{DSPPDSession: new(QualcommPDSession(3))}},
		{"dsp encoding high", QualcommOptions{DSPEncoding: new(QualcommDSPEncoding(2))}},
		{"opt level high", QualcommOptions{OptimizationLevel: new(QualcommOptimizationLevel(3))}},
		{"graph priority high", QualcommOptions{GraphPriority: new(QualcommGraphPriority(5))}},
		{"io mem type high", QualcommOptions{GraphIOTensorMemType: new(QualcommGraphIOTensorMemType(2))}},
		{"lpai target high", QualcommOptions{LPAITarget: new(QualcommLPAITarget(4))}},
		{"lpai client perf high", QualcommOptions{LPAIClientPerfType: new(QualcommLPAIClientPerfType(3))}},
		{"lpai affinity high", QualcommOptions{LPAICoreAffinityType: new(QualcommLPAICoreAffinityType(3))}},
		{"tensor dump quote", QualcommOptions{TensorDumpDir: `a"b`}},
		{"qnn lib dir newline", QualcommOptions{QNNLibDir: "a\nb"}},
		{"dsp skel dir nul", QualcommOptions{DSPSkelDir: "a\x00b"}},
		{"lpai config cr", QualcommOptions{LPAIPrepareConfig: "a\rb"}},
		{"custom pkg semicolon", QualcommOptions{CustomOpPackage: &QualcommCustomOpPackage{Name: "a;b"}}},
		{"custom pkg quote", QualcommOptions{CustomOpPackage: &QualcommCustomOpPackage{Target: `a"b`}}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := tc.opts.ToTOML()
			if !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("got err=%v, want ErrInvalidArgument", err)
			}
		})
	}

	var nilOpts *Options
	if err := nilOpts.AddQualcommOptions(QualcommOptions{}); !errors.Is(err, ErrClosed) {
		t.Fatalf("nil Options got %v, want ErrClosed", err)
	}
}
