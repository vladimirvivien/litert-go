package litert

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

// Accelerator selects target hardware execution delegates (LiteRtHwAccelerators).
type Accelerator int32

const (
	AccelNone Accelerator = 0
	AccelCPU  Accelerator = 1 << 0
	AccelGPU  Accelerator = 1 << 1
	AccelNPU  Accelerator = 1 << 2
)

// String formats a as a human-readable accelerator flag combination.
func (a Accelerator) String() string {
	if a == AccelNone {
		return "none"
	}
	var parts []string
	rem := a
	if rem&AccelCPU != 0 {
		parts = append(parts, "CPU")
		rem &^= AccelCPU
	}
	if rem&AccelGPU != 0 {
		parts = append(parts, "GPU")
		rem &^= AccelGPU
	}
	if rem&AccelNPU != 0 {
		parts = append(parts, "NPU")
		rem &^= AccelNPU
	}
	if rem != 0 {
		parts = append(parts, fmt.Sprintf("0x%x", int32(rem)))
	}
	return strings.Join(parts, "|")
}

// BufferType identifies a LiteRtTensorBuffer backing storage kind.
type BufferType int32

const (
	BufferUnknown           BufferType = 0
	BufferHostMemory        BufferType = 1
	BufferAHWB              BufferType = 2
	BufferION               BufferType = 3
	BufferDMABuf            BufferType = 4
	BufferFastRPC           BufferType = 5
	BufferGLBuffer          BufferType = 6
	BufferGLTexture         BufferType = 7
	BufferOpenCLBuffer      BufferType = 10
	BufferOpenCLBufferFP16  BufferType = 11
	BufferOpenCLTexture     BufferType = 12
	BufferOpenCLTextureFP16 BufferType = 13
	BufferOpenCLPacked      BufferType = 14
	BufferOpenCLImage       BufferType = 15
	BufferOpenCLImageFP16   BufferType = 16
	BufferWebGPUBuffer      BufferType = 20
	BufferWebGPUBufferFP16  BufferType = 21
	BufferWebGPUTexture     BufferType = 22
	BufferWebGPUTextureFP16 BufferType = 23
	BufferWebGPUImage       BufferType = 24
	BufferWebGPUImageFP16   BufferType = 25
	BufferWebGPUPacked      BufferType = 26
	BufferMetalBuffer       BufferType = 30
	BufferMetalBufferFP16   BufferType = 31
	BufferMetalTexture      BufferType = 32
	BufferMetalTextureFP16  BufferType = 33
	BufferMetalPacked       BufferType = 34
	BufferVulkanBuffer      BufferType = 40
	BufferVulkanBufferFP16  BufferType = 41
	BufferVulkanTexture     BufferType = 42
	BufferVulkanTextureFP16 BufferType = 43
	BufferVulkanImage       BufferType = 44
	BufferVulkanImageFP16   BufferType = 45
	BufferVulkanPacked      BufferType = 46
	BufferUserCustom        BufferType = 100
	BufferOpenVINO          BufferType = 100
	BufferNvidiaCUDA        BufferType = 101
	BufferAppleCoreAI       BufferType = 102
	BufferUserCustomEnd     BufferType = 199
)

// IsUserCustom reports whether b falls within the vendor/user custom buffer
// type range [BufferUserCustom, BufferUserCustomEnd].
func (b BufferType) IsUserCustom() bool {
	return b >= BufferUserCustom && b <= BufferUserCustomEnd
}

// String returns a concise name for the buffer storage kind.
func (b BufferType) String() string {
	switch b {
	case BufferUnknown:
		return "unknown"
	case BufferHostMemory:
		return "host_memory"
	case BufferAHWB:
		return "ahwb"
	case BufferION:
		return "ion"
	case BufferDMABuf:
		return "dmabuf"
	case BufferFastRPC:
		return "fastrpc"
	case BufferGLBuffer:
		return "gl_buffer"
	case BufferGLTexture:
		return "gl_texture"
	case BufferOpenCLBuffer:
		return "opencl_buffer"
	case BufferOpenCLBufferFP16:
		return "opencl_buffer_fp16"
	case BufferOpenCLTexture:
		return "opencl_texture"
	case BufferOpenCLTextureFP16:
		return "opencl_texture_fp16"
	case BufferOpenCLPacked:
		return "opencl_packed"
	case BufferOpenCLImage:
		return "opencl_image"
	case BufferOpenCLImageFP16:
		return "opencl_image_fp16"
	case BufferWebGPUBuffer:
		return "webgpu_buffer"
	case BufferWebGPUBufferFP16:
		return "webgpu_buffer_fp16"
	case BufferWebGPUTexture:
		return "webgpu_texture"
	case BufferWebGPUTextureFP16:
		return "webgpu_texture_fp16"
	case BufferWebGPUImage:
		return "webgpu_image"
	case BufferWebGPUImageFP16:
		return "webgpu_image_fp16"
	case BufferWebGPUPacked:
		return "webgpu_packed"
	case BufferMetalBuffer:
		return "metal_buffer"
	case BufferMetalBufferFP16:
		return "metal_buffer_fp16"
	case BufferMetalTexture:
		return "metal_texture"
	case BufferMetalTextureFP16:
		return "metal_texture_fp16"
	case BufferMetalPacked:
		return "metal_packed"
	case BufferVulkanBuffer:
		return "vulkan_buffer"
	case BufferVulkanBufferFP16:
		return "vulkan_buffer_fp16"
	case BufferVulkanTexture:
		return "vulkan_texture"
	case BufferVulkanTextureFP16:
		return "vulkan_texture_fp16"
	case BufferVulkanImage:
		return "vulkan_image"
	case BufferVulkanImageFP16:
		return "vulkan_image_fp16"
	case BufferVulkanPacked:
		return "vulkan_packed"
	case BufferUserCustom:
		return "user_custom"
	case BufferNvidiaCUDA:
		return "nvidia_cuda"
	case BufferAppleCoreAI:
		return "apple_coreai"
	default:
		return fmt.Sprintf("BufferType(%d)", int32(b))
	}
}

// LockMode controls host mapping access for TensorBuffer.Lock.
type LockMode int32

const (
	LockRead      LockMode = 0
	LockWrite     LockMode = 1
	LockReadWrite LockMode = 2
)

// String returns the canonical name for the lock mode.
func (m LockMode) String() string {
	switch m {
	case LockRead:
		return "read"
	case LockWrite:
		return "write"
	case LockReadWrite:
		return "read_write"
	default:
		return fmt.Sprintf("LockMode(%d)", int32(m))
	}
}

// LogSeverity selects the minimum runtime log threshold.
type LogSeverity int64

const (
	LogVerbose LogSeverity = 0
	LogInfo    LogSeverity = 1
	LogWarning LogSeverity = 2
	LogError   LogSeverity = 3
	LogFatal   LogSeverity = 4
	LogNone    LogSeverity = 5
)

// String returns the canonical name for the log severity.
func (s LogSeverity) String() string {
	switch s {
	case LogVerbose:
		return "verbose"
	case LogInfo:
		return "info"
	case LogWarning:
		return "warning"
	case LogError:
		return "error"
	case LogFatal:
		return "fatal"
	case LogNone:
		return "none"
	default:
		return fmt.Sprintf("LogSeverity(%d)", int64(s))
	}
}

// ElementType represents a LiteRtElementType tensor scalar dtype.
type ElementType int32

const (
	ElementNone         ElementType = 0
	ElementFloat32      ElementType = 1
	ElementInt32        ElementType = 2
	ElementUInt8        ElementType = 3
	ElementInt64        ElementType = 4
	ElementString       ElementType = 5
	ElementBool         ElementType = 6
	ElementInt16        ElementType = 7
	ElementComplex64    ElementType = 8
	ElementInt8         ElementType = 9
	ElementFloat16      ElementType = 10
	ElementFloat64      ElementType = 11
	ElementComplex128   ElementType = 12
	ElementUInt64       ElementType = 13
	ElementResource     ElementType = 14
	ElementVariant      ElementType = 15
	ElementUInt32       ElementType = 16
	ElementUInt16       ElementType = 17
	ElementInt4         ElementType = 18
	ElementBFloat16     ElementType = 19
	ElementInt2         ElementType = 20
	ElementUInt4        ElementType = 21
	ElementFloat8E4M3FN ElementType = 22
	ElementFloat8E5M2   ElementType = 23
)

// String returns a concise name for the element type.
func (e ElementType) String() string {
	switch e {
	case ElementNone:
		return "none"
	case ElementFloat32:
		return "f32"
	case ElementInt32:
		return "i32"
	case ElementUInt8:
		return "u8"
	case ElementInt64:
		return "i64"
	case ElementString:
		return "string"
	case ElementBool:
		return "bool"
	case ElementInt16:
		return "i16"
	case ElementComplex64:
		return "c64"
	case ElementInt8:
		return "i8"
	case ElementFloat16:
		return "f16"
	case ElementFloat64:
		return "f64"
	case ElementComplex128:
		return "c128"
	case ElementUInt64:
		return "u64"
	case ElementResource:
		return "resource"
	case ElementVariant:
		return "variant"
	case ElementUInt32:
		return "u32"
	case ElementUInt16:
		return "u16"
	case ElementInt4:
		return "i4"
	case ElementBFloat16:
		return "bf16"
	case ElementInt2:
		return "i2"
	case ElementUInt4:
		return "u4"
	case ElementFloat8E4M3FN:
		return "f8e4m3fn"
	case ElementFloat8E5M2:
		return "f8e5m2"
	default:
		return fmt.Sprintf("elem(%d)", int32(e))
	}
}

// ByteSize returns the per-element storage size in bytes for byte-aligned dtypes.
// Sub-byte packed types (Int2, Int4, UInt4) and variable-length types report false.
func (e ElementType) ByteSize() (int, bool) {
	switch e {
	case ElementBool, ElementInt8, ElementUInt8, ElementFloat8E4M3FN, ElementFloat8E5M2:
		return 1, true
	case ElementInt16, ElementUInt16, ElementFloat16, ElementBFloat16:
		return 2, true
	case ElementInt32, ElementUInt32, ElementFloat32:
		return 4, true
	case ElementInt64, ElementUInt64, ElementFloat64, ElementComplex64:
		return 8, true
	case ElementComplex128:
		return 16, true
	default:
		return 0, false
	}
}

// Layout describes a tensor's resolved dimensions and optional explicit strides.
type Layout struct {
	Shape      tensor.Shape
	HasStrides bool
	Strides    []uint32
}

// Rank returns the number of dimensions in l.Shape.
func (l Layout) Rank() int { return len(l.Shape) }

// Clone returns an independent copy of l.
func (l Layout) Clone() Layout {
	return Layout{
		Shape:      l.Shape.Clone(),
		HasStrides: l.HasStrides,
		Strides:    slices.Clone(l.Strides),
	}
}

// TensorType describes an element type, shape, and optional explicit strides.
type TensorType struct {
	ElementType ElementType
	Shape       tensor.Shape
	HasStrides  bool
	Strides     []uint32
	Unranked    bool
}

// TensorShape implements tensor.HasShape.
func (tt TensorType) TensorShape() tensor.Shape { return tt.Shape }

// IsDynamic reports whether the tensor is unranked or contains any dimension < 0.
func (tt TensorType) IsDynamic() bool {
	return tt.Unranked || tt.Shape.IsDynamic()
}

// NumElements computes the total scalar element count when all dimensions are static (>= 0).
func (tt TensorType) NumElements() (int, bool) {
	if tt.Unranked {
		return 0, false
	}
	n, err := tt.Shape.NumElements()
	if err != nil {
		return 0, false
	}
	return n, true
}

// ByteSize computes the packed payload size in bytes for statically shaped,
// byte-aligned element types.
func (tt TensorType) ByteSize() (uint64, bool) {
	n, ok := tt.NumElements()
	if !ok {
		return 0, false
	}
	elemBytes, ok := tt.ElementType.ByteSize()
	if !ok {
		return 0, false
	}
	un := uint64(n)
	ue := uint64(elemBytes)
	if ue > 0 && un > math.MaxUint64/ue {
		return 0, false
	}
	return un * ue, true
}

// String formats tt compactly (for example "f32[1, 224, 224, 3]" or "f32[*]").
func (tt TensorType) String() string {
	if tt.Unranked {
		return fmt.Sprintf("%s[*]", tt.ElementType.String())
	}
	return fmt.Sprintf("%s%s", tt.ElementType.String(), tt.Shape.String())
}

// QuantizationType identifies a LiteRtQuantizationTypeId scheme.
type QuantizationType int32

const (
	QuantNone       QuantizationType = 0
	QuantPerTensor  QuantizationType = 1
	QuantPerChannel QuantizationType = 2
	QuantBlockWise  QuantizationType = 3
)

// String returns the canonical name for the quantization scheme.
func (q QuantizationType) String() string {
	switch q {
	case QuantNone:
		return "none"
	case QuantPerTensor:
		return "per_tensor"
	case QuantPerChannel:
		return "per_channel"
	case QuantBlockWise:
		return "block_wise"
	default:
		return fmt.Sprintf("QuantizationType(%d)", int32(q))
	}
}

// Quantization holds per-tensor, per-channel, or block-wise affine quantization parameters.
type Quantization struct {
	Type         QuantizationType
	Scale        float32
	ZeroPoint    int64
	QuantizedDim int32
	BlockSize    int32
	Scales       []float32
	ZeroPoints   []int64
}

// TensorSpec describes a signature or subgraph input/output tensor.
type TensorSpec struct {
	Name         string
	Type         TensorType
	Quantization Quantization
}

// TensorShape implements tensor.HasShape.
func (sp TensorSpec) TensorShape() tensor.Shape { return sp.Type.Shape }

// String formats sp as "<name>: <type>".
func (sp TensorSpec) String() string {
	if sp.Name == "" {
		return sp.Type.String()
	}
	return fmt.Sprintf("%s: %s", sp.Name, sp.Type.String())
}

// BufferRequirements describes the size, alignment, and supported storage types
// required by a compiled model input or output tensor.
type BufferRequirements struct {
	BufferSize     uint64
	Alignment      uint64
	SupportedTypes []BufferType
}

// AcceleratorDelegation summarizes nodes and partitions delegated to one accelerator.
type AcceleratorDelegation struct {
	Name               string
	HardwareType       Accelerator
	DelegatedNodeCount int
	PartitionCount     int
}

// AcceleratorInfo describes a hardware accelerator registered with a LiteRT
// Environment. Name and Version are populated when the loaded runtime exports
// accelerator metadata symbols; HardwareSupport is always populated.
type AcceleratorInfo struct {
	Index           int
	Name            string
	HardwareSupport Accelerator
	Version         string
}

// String formats a concise human-readable description of a.
func (a AcceleratorInfo) String() string {
	switch {
	case a.Name != "" && a.Version != "":
		return fmt.Sprintf("%s (%s, v%s)", a.Name, a.HardwareSupport, a.Version)
	case a.Name != "":
		return fmt.Sprintf("%s (%s)", a.Name, a.HardwareSupport)
	case a.Version != "":
		return fmt.Sprintf("accelerator[%d] (%s, v%s)", a.Index, a.HardwareSupport, a.Version)
	default:
		return fmt.Sprintf("accelerator[%d] (%s)", a.Index, a.HardwareSupport)
	}
}

// DelegationMetrics describes operation delegation across a compiled model.
type DelegationMetrics struct {
	TotalNodeCount int
	Accelerators   []AcceleratorDelegation
}
