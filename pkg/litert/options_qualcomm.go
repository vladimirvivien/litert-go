package litert

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// QualcommLogLevel selects logging verbosity for Qualcomm SDK libraries.
type QualcommLogLevel int

const (
	QualcommLogOff     QualcommLogLevel = 0
	QualcommLogError   QualcommLogLevel = 1
	QualcommLogWarn    QualcommLogLevel = 2
	QualcommLogInfo    QualcommLogLevel = 3
	QualcommLogVerbose QualcommLogLevel = 4
	QualcommLogDebug   QualcommLogLevel = 5
)

// QualcommGraphPriority selects Qualcomm graph execution priority.
type QualcommGraphPriority int

const (
	QualcommGraphPriorityDefault    QualcommGraphPriority = 0
	QualcommGraphPriorityLow        QualcommGraphPriority = 1
	QualcommGraphPriorityNormal     QualcommGraphPriority = 2
	QualcommGraphPriorityNormalHigh QualcommGraphPriority = 3
	QualcommGraphPriorityHigh       QualcommGraphPriority = 4
)

// QualcommProfiling selects Qualcomm profiling granularity.
type QualcommProfiling int

const (
	QualcommProfilingOff      QualcommProfiling = 0
	QualcommProfilingBasic    QualcommProfiling = 1
	QualcommProfilingDetailed QualcommProfiling = 2
	QualcommProfilingLinting  QualcommProfiling = 3
	QualcommProfilingOptrace  QualcommProfiling = 4
)

// QualcommBackend selects the Qualcomm QNN backend.
type QualcommBackend int

const (
	QualcommBackendUndefined QualcommBackend = 0
	QualcommBackendGPU       QualcommBackend = 1
	QualcommBackendHTP       QualcommBackend = 2
	QualcommBackendDSP       QualcommBackend = 3
	QualcommBackendIR        QualcommBackend = 4
	QualcommBackendLPAI      QualcommBackend = 5
)

// QualcommOpNameFormat selects QNN operation name formatting.
type QualcommOpNameFormat int

const (
	QualcommOpNameFormatBasic    QualcommOpNameFormat = 0
	QualcommOpNameFormatDetailed QualcommOpNameFormat = 1
)

// QualcommGraphIOTensorMemType selects MemHandle vs raw graph I/O buffers.
type QualcommGraphIOTensorMemType int

const (
	QualcommGraphIOTensorMemRaw    QualcommGraphIOTensorMemType = 0
	QualcommGraphIOTensorMemHandle QualcommGraphIOTensorMemType = 1
)

// QualcommHTPPerformanceMode selects the HTP power/performance mode.
type QualcommHTPPerformanceMode int

const (
	QualcommHTPPerformanceDefault           QualcommHTPPerformanceMode = 0
	QualcommHTPPerformanceSustainedHigh     QualcommHTPPerformanceMode = 1
	QualcommHTPPerformanceBurst             QualcommHTPPerformanceMode = 2
	QualcommHTPPerformanceHigh              QualcommHTPPerformanceMode = 3
	QualcommHTPPerformancePowerSaver        QualcommHTPPerformanceMode = 4
	QualcommHTPPerformanceLowPowerSaver     QualcommHTPPerformanceMode = 5
	QualcommHTPPerformanceHighPowerSaver    QualcommHTPPerformanceMode = 6
	QualcommHTPPerformanceLowBalanced       QualcommHTPPerformanceMode = 7
	QualcommHTPPerformanceBalanced          QualcommHTPPerformanceMode = 8
	QualcommHTPPerformanceExtremePowerSaver QualcommHTPPerformanceMode = 9
)

// QualcommDSPPerformanceMode selects the DSP power/performance mode.
type QualcommDSPPerformanceMode int

const (
	QualcommDSPPerformanceDefault        QualcommDSPPerformanceMode = 0
	QualcommDSPPerformanceSustainedHigh  QualcommDSPPerformanceMode = 1
	QualcommDSPPerformanceBurst          QualcommDSPPerformanceMode = 2
	QualcommDSPPerformanceHigh           QualcommDSPPerformanceMode = 3
	QualcommDSPPerformancePowerSaver     QualcommDSPPerformanceMode = 4
	QualcommDSPPerformanceLowPowerSaver  QualcommDSPPerformanceMode = 5
	QualcommDSPPerformanceHighPowerSaver QualcommDSPPerformanceMode = 6
	QualcommDSPPerformanceLowBalanced    QualcommDSPPerformanceMode = 7
	QualcommDSPPerformanceBalanced       QualcommDSPPerformanceMode = 8
)

// QualcommPerfCtrlMode selects manual vs automatic performance voting.
type QualcommPerfCtrlMode int

const (
	QualcommPerfCtrlManual QualcommPerfCtrlMode = 0
	QualcommPerfCtrlAuto   QualcommPerfCtrlMode = 1
)

// QualcommPDSession selects the Process Domain session type for HTP/DSP.
type QualcommPDSession int

const (
	QualcommPDUnsigned QualcommPDSession = 0
	QualcommPDSigned   QualcommPDSession = 1
	QualcommPDAdaptive QualcommPDSession = 2
)

// QualcommDSPEncoding selects static vs dynamic DSP encoding.
type QualcommDSPEncoding int

const (
	QualcommDSPEncodingStatic  QualcommDSPEncoding = 0
	QualcommDSPEncodingDynamic QualcommDSPEncoding = 1
)

// QualcommOptimizationLevel selects the HTP optimization level.
type QualcommOptimizationLevel int

const (
	QualcommOptimizeForInference   QualcommOptimizationLevel = 0
	QualcommOptimizeForPrepare     QualcommOptimizationLevel = 1
	QualcommOptimizeForInferenceO3 QualcommOptimizationLevel = 2
)

// QualcommLPAITarget selects the LPAI execution target.
type QualcommLPAITarget int

const (
	QualcommLPAITargetX86       QualcommLPAITarget = 0
	QualcommLPAITargetARM       QualcommLPAITarget = 1
	QualcommLPAITargetADSP      QualcommLPAITarget = 2
	QualcommLPAITargetTensilica QualcommLPAITarget = 3
)

// QualcommLPAIClientPerfType selects the LPAI client performance hint.
type QualcommLPAIClientPerfType int

const (
	QualcommLPAIClientPerfDefault     QualcommLPAIClientPerfType = 0
	QualcommLPAIClientPerfRealTime    QualcommLPAIClientPerfType = 1
	QualcommLPAIClientPerfNonRealTime QualcommLPAIClientPerfType = 2
)

// QualcommLPAICoreAffinityType selects LPAI core affinity behavior.
type QualcommLPAICoreAffinityType int

const (
	QualcommLPAICoreAffinityDefault QualcommLPAICoreAffinityType = 0
	QualcommLPAICoreAffinitySoft    QualcommLPAICoreAffinityType = 1
	QualcommLPAICoreAffinityHard    QualcommLPAICoreAffinityType = 2
)

// QualcommCustomOpPackage configures a custom QNN operator package.
type QualcommCustomOpPackage struct {
	Name                string
	InterfaceProvider   string
	CompilePackagePath  string
	DispatchPackagePath string
	Target              string
}

// QualcommOptions configures the Qualcomm vendor plugin opaque payload
// ("qualcomm").
type QualcommOptions struct {
	LogLevel                        *QualcommLogLevel
	Profiling                       *QualcommProfiling
	UseInt64BiasAsInt32             *bool
	Backend                         *QualcommBackend
	EnableWeightSharing             *bool
	EnableJustInTime                *bool
	OpNameFormat                    *QualcommOpNameFormat
	UseConvHMX                      *bool
	UseFoldReLU                     *bool
	HTPDLBC                         *bool
	HTPDLBCWeights                  *bool
	HTPPPoint                       *int32
	HTPWeightSharingChannelTileSize *int32
	HTPPerformanceMode              *QualcommHTPPerformanceMode
	DSPPerformanceMode              *QualcommDSPPerformanceMode
	HTPPerfCtrlMode                 *QualcommPerfCtrlMode
	HTPPDSession                    *QualcommPDSession
	DSPPerfCtrlMode                 *QualcommPerfCtrlMode
	DSPPDSession                    *QualcommPDSession
	DSPEncoding                     *QualcommDSPEncoding
	DumpTensorIDs                   []int32
	TensorDumpDir                   string
	IRJsonDir                       string
	DLCDir                          string
	GraphTransform                  string
	VTCMSize                        *uint32
	HTPDeviceID                     *uint32
	HTPContextInitAcceleration      *bool
	NumHVXThreads                   *uint32
	HTPFileReadMemoryBudgetMB       *uint32
	OptimizationLevel               *QualcommOptimizationLevel
	GraphPriority                   *QualcommGraphPriority
	SaverOutputDir                  string
	SchematicDir                    string
	GraphIOTensorMemType            *QualcommGraphIOTensorMemType
	CustomOpPackage                 *QualcommCustomOpPackage
	LPAITarget                      *QualcommLPAITarget
	LPAIFPS                         *uint32
	LPAIFTRTRatio                   *uint32
	LPAIClientPerfType              *QualcommLPAIClientPerfType
	LPAICoreAffinityType            *QualcommLPAICoreAffinityType
	LPAICoreSelection               *uint32
	LPAIPrepareConfig               string
	QNNLibDir                       string
	DSPSkelDir                      string
}

func (q QualcommOptions) clone() QualcommOptions {
	out := q
	out.LogLevel = clonePtr(q.LogLevel)
	out.Profiling = clonePtr(q.Profiling)
	out.UseInt64BiasAsInt32 = clonePtr(q.UseInt64BiasAsInt32)
	out.Backend = clonePtr(q.Backend)
	out.EnableWeightSharing = clonePtr(q.EnableWeightSharing)
	out.EnableJustInTime = clonePtr(q.EnableJustInTime)
	out.OpNameFormat = clonePtr(q.OpNameFormat)
	out.UseConvHMX = clonePtr(q.UseConvHMX)
	out.UseFoldReLU = clonePtr(q.UseFoldReLU)
	out.HTPDLBC = clonePtr(q.HTPDLBC)
	out.HTPDLBCWeights = clonePtr(q.HTPDLBCWeights)
	out.HTPPPoint = clonePtr(q.HTPPPoint)
	out.HTPWeightSharingChannelTileSize = clonePtr(q.HTPWeightSharingChannelTileSize)
	out.HTPPerformanceMode = clonePtr(q.HTPPerformanceMode)
	out.DSPPerformanceMode = clonePtr(q.DSPPerformanceMode)
	out.HTPPerfCtrlMode = clonePtr(q.HTPPerfCtrlMode)
	out.HTPPDSession = clonePtr(q.HTPPDSession)
	out.DSPPerfCtrlMode = clonePtr(q.DSPPerfCtrlMode)
	out.DSPPDSession = clonePtr(q.DSPPDSession)
	out.DSPEncoding = clonePtr(q.DSPEncoding)
	out.DumpTensorIDs = slices.Clone(q.DumpTensorIDs)
	out.VTCMSize = clonePtr(q.VTCMSize)
	out.HTPDeviceID = clonePtr(q.HTPDeviceID)
	out.HTPContextInitAcceleration = clonePtr(q.HTPContextInitAcceleration)
	out.NumHVXThreads = clonePtr(q.NumHVXThreads)
	out.HTPFileReadMemoryBudgetMB = clonePtr(q.HTPFileReadMemoryBudgetMB)
	out.OptimizationLevel = clonePtr(q.OptimizationLevel)
	out.GraphPriority = clonePtr(q.GraphPriority)
	out.GraphIOTensorMemType = clonePtr(q.GraphIOTensorMemType)
	out.CustomOpPackage = clonePtr(q.CustomOpPackage)
	out.LPAITarget = clonePtr(q.LPAITarget)
	out.LPAIFPS = clonePtr(q.LPAIFPS)
	out.LPAIFTRTRatio = clonePtr(q.LPAIFTRTRatio)
	out.LPAIClientPerfType = clonePtr(q.LPAIClientPerfType)
	out.LPAICoreAffinityType = clonePtr(q.LPAICoreAffinityType)
	out.LPAICoreSelection = clonePtr(q.LPAICoreSelection)
	return out
}

func validateEnumRange[T ~int](op, field string, v *T, minVal, maxVal T) error {
	if v != nil && (*v < minVal || *v > maxVal) {
		return &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid %s %d", field, int(*v))}
	}
	return nil
}

// Validate checks QualcommOptions constraints matching LiteRT 2.5.0's C API.
func (q QualcommOptions) Validate() error {
	const op = "QualcommOptions"
	for _, err := range []error{
		validateEnumRange(op, "log_level", q.LogLevel, QualcommLogOff, QualcommLogDebug),
		validateEnumRange(op, "profiling", q.Profiling, QualcommProfilingOff, QualcommProfilingOptrace),
		validateEnumRange(op, "qnn_backend", q.Backend, QualcommBackendUndefined, QualcommBackendLPAI),
		validateEnumRange(op, "op_name_format", q.OpNameFormat, QualcommOpNameFormatBasic, QualcommOpNameFormatDetailed),
		validateEnumRange(op, "htp_performance_mode", q.HTPPerformanceMode, QualcommHTPPerformanceDefault, QualcommHTPPerformanceExtremePowerSaver),
		validateEnumRange(op, "dsp_performance_mode", q.DSPPerformanceMode, QualcommDSPPerformanceDefault, QualcommDSPPerformanceBalanced),
		validateEnumRange(op, "htp_perf_ctrl_mode", q.HTPPerfCtrlMode, QualcommPerfCtrlManual, QualcommPerfCtrlAuto),
		validateEnumRange(op, "htp_pd_session", q.HTPPDSession, QualcommPDUnsigned, QualcommPDAdaptive),
		validateEnumRange(op, "dsp_perf_ctrl_mode", q.DSPPerfCtrlMode, QualcommPerfCtrlManual, QualcommPerfCtrlAuto),
		validateEnumRange(op, "dsp_pd_session", q.DSPPDSession, QualcommPDUnsigned, QualcommPDAdaptive),
		validateEnumRange(op, "dsp_encoding", q.DSPEncoding, QualcommDSPEncodingStatic, QualcommDSPEncodingDynamic),
		validateEnumRange(op, "optimization_level", q.OptimizationLevel, QualcommOptimizeForInference, QualcommOptimizeForInferenceO3),
		validateEnumRange(op, "graph_priority", q.GraphPriority, QualcommGraphPriorityDefault, QualcommGraphPriorityHigh),
		validateEnumRange(op, "graph_io_tensor_mem_type", q.GraphIOTensorMemType, QualcommGraphIOTensorMemRaw, QualcommGraphIOTensorMemHandle),
		validateEnumRange(op, "lpai_target", q.LPAITarget, QualcommLPAITargetX86, QualcommLPAITargetTensilica),
		validateEnumRange(op, "lpai_client_perf_type", q.LPAIClientPerfType, QualcommLPAIClientPerfDefault, QualcommLPAIClientPerfNonRealTime),
		validateEnumRange(op, "lpai_core_affinity_type", q.LPAICoreAffinityType, QualcommLPAICoreAffinityDefault, QualcommLPAICoreAffinityHard),
	} {
		if err != nil {
			return err
		}
	}
	for _, kv := range []struct{ key, val string }{
		{"tensor_dump_dir", q.TensorDumpDir},
		{"ir_json_dir", q.IRJsonDir},
		{"dlc_dir", q.DLCDir},
		{"graph_transform", q.GraphTransform},
		{"saver_output_dir", q.SaverOutputDir},
		{"schematic_dir", q.SchematicDir},
		{"lpai_prepare_config", q.LPAIPrepareConfig},
		{"qnn_lib_dir", q.QNNLibDir},
		{"dsp_skel_dir", q.DSPSkelDir},
	} {
		if err := validateTOMLString(op, kv.key, kv.val); err != nil {
			return err
		}
	}
	if q.CustomOpPackage != nil {
		for _, kv := range []struct{ key, val string }{
			{"custom_op_package.name", q.CustomOpPackage.Name},
			{"custom_op_package.interface_provider", q.CustomOpPackage.InterfaceProvider},
			{"custom_op_package.compile_package_path", q.CustomOpPackage.CompilePackagePath},
			{"custom_op_package.dispatch_package_path", q.CustomOpPackage.DispatchPackagePath},
			{"custom_op_package.target", q.CustomOpPackage.Target},
		} {
			if err := validateTOMLString(op, kv.key, kv.val); err != nil {
				return err
			}
			if strings.ContainsRune(kv.val, ';') {
				return &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("%s cannot contain ';'", kv.key)}
			}
		}
	}
	return nil
}

// ToTOML serializes QualcommOptions using LiteRT's "qualcomm" TOML schema.
func (q QualcommOptions) ToTOML() (string, error) {
	if err := q.Validate(); err != nil {
		return "", err
	}
	var b strings.Builder
	writeTOMLEnum(&b, "log_level", q.LogLevel)
	writeTOMLEnum(&b, "profiling", q.Profiling)
	writeTOMLBool(&b, "use_int64_bias_as_int32", q.UseInt64BiasAsInt32)
	writeTOMLEnum(&b, "qnn_backend", q.Backend)
	writeTOMLBool(&b, "enable_weight_sharing", q.EnableWeightSharing)
	writeTOMLBool(&b, "enable_just_in_time", q.EnableJustInTime)
	writeTOMLEnum(&b, "op_name_format", q.OpNameFormat)
	writeTOMLBool(&b, "use_conv_hmx", q.UseConvHMX)
	writeTOMLBool(&b, "use_fold_relu", q.UseFoldReLU)
	writeTOMLBool(&b, "htp_dlbc", q.HTPDLBC)
	writeTOMLBool(&b, "htp_dlbc_weights", q.HTPDLBCWeights)
	writeTOMLInt32(&b, "htp_p_point", q.HTPPPoint)
	writeTOMLInt32(&b, "htp_weight_sharing_channel_tile_size", q.HTPWeightSharingChannelTileSize)
	writeTOMLEnum(&b, "htp_performance_mode", q.HTPPerformanceMode)
	writeTOMLEnum(&b, "dsp_performance_mode", q.DSPPerformanceMode)
	writeTOMLEnum(&b, "htp_perf_ctrl_mode", q.HTPPerfCtrlMode)
	writeTOMLEnum(&b, "htp_pd_session", q.HTPPDSession)
	writeTOMLEnum(&b, "dsp_perf_ctrl_mode", q.DSPPerfCtrlMode)
	writeTOMLEnum(&b, "dsp_pd_session", q.DSPPDSession)
	writeTOMLEnum(&b, "dsp_encoding", q.DSPEncoding)
	if len(q.DumpTensorIDs) > 0 {
		idStrings := make([]string, len(q.DumpTensorIDs))
		for i, id := range q.DumpTensorIDs {
			idStrings[i] = strconv.FormatInt(int64(id), 10)
		}
		writeTOMLStringArray(&b, "dump_tensor_ids", idStrings)
	}
	writeTOMLString(&b, "tensor_dump_dir", q.TensorDumpDir)
	writeTOMLString(&b, "ir_json_dir", q.IRJsonDir)
	writeTOMLString(&b, "dlc_dir", q.DLCDir)
	writeTOMLString(&b, "graph_transform", q.GraphTransform)
	writeTOMLUint32(&b, "vtcm_size", q.VTCMSize)
	writeTOMLUint32(&b, "htp_device_id", q.HTPDeviceID)
	writeTOMLBool(&b, "htp_context_init_acceleration", q.HTPContextInitAcceleration)
	writeTOMLUint32(&b, "num_hvx_threads", q.NumHVXThreads)
	writeTOMLUint32(&b, "htp_file_read_memory_budget_mb", q.HTPFileReadMemoryBudgetMB)
	writeTOMLEnum(&b, "optimization_level", q.OptimizationLevel)
	writeTOMLEnum(&b, "graph_priority", q.GraphPriority)
	writeTOMLString(&b, "saver_output_dir", q.SaverOutputDir)
	writeTOMLString(&b, "schematic_dir", q.SchematicDir)
	writeTOMLEnum(&b, "graph_io_tensor_mem_type", q.GraphIOTensorMemType)
	if q.CustomOpPackage != nil {
		pkg := q.CustomOpPackage
		packed := "name:" + pkg.Name +
			";interface_provider:" + pkg.InterfaceProvider +
			";compile_package_path:" + pkg.CompilePackagePath +
			";dispatch_package_path:" + pkg.DispatchPackagePath +
			";target:" + pkg.Target + ";"
		writeTOMLString(&b, "custom_op_package", packed)
	}
	writeTOMLEnum(&b, "lpai_target", q.LPAITarget)
	writeTOMLUint32(&b, "lpai_fps", q.LPAIFPS)
	writeTOMLUint32(&b, "lpai_ftrt_ratio", q.LPAIFTRTRatio)
	writeTOMLEnum(&b, "lpai_client_perf_type", q.LPAIClientPerfType)
	writeTOMLEnum(&b, "lpai_core_affinity_type", q.LPAICoreAffinityType)
	writeTOMLUint32(&b, "lpai_core_selection", q.LPAICoreSelection)
	writeTOMLString(&b, "lpai_prepare_config", q.LPAIPrepareConfig)
	writeTOMLString(&b, "qnn_lib_dir", q.QNNLibDir)
	writeTOMLString(&b, "dsp_skel_dir", q.DSPSkelDir)
	return b.String(), nil
}

// AddQualcommOptions attaches validated Qualcomm options under identifier
// "qualcomm".
func (o *Options) AddQualcommOptions(cfg QualcommOptions) error {
	if !o.valid() {
		return ErrClosed
	}
	toml, err := cfg.ToTOML()
	if err != nil {
		return err
	}
	if toml == "" {
		return nil
	}
	return o.AddOpaqueOption("qualcomm", toml)
}
