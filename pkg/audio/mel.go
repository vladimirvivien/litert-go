package audio

import (
	"fmt"
	"math"
	"math/bits"
	"sync"
)

// MelConfig configures sliding-window STFT and log-mel spectrogram extraction.
type MelConfig struct {
	SampleRate     int
	FrameLength    int
	HopLength      int
	FFTLength      int
	NumMelBins     int
	MelLowHz       float64
	MelHighHz      float64
	LogFloor       float64
	PeriodicWindow bool
}

// DefaultYAMNetConfig returns the standard 16 kHz / 64-mel configuration
// (25 ms frame, 10 ms hop, 512-point FFT, 125–7500 Hz).
func DefaultYAMNetConfig() MelConfig {
	return MelConfig{
		SampleRate:     16000,
		FrameLength:    400,
		HopLength:      160,
		FFTLength:      512,
		NumMelBins:     64,
		MelLowHz:       125.0,
		MelHighHz:      7500.0,
		LogFloor:       0.001,
		PeriodicWindow: true,
	}
}

// DefaultWhisperConfig returns a 16 kHz / 80-mel configuration (512-point radix-2 FFT).
func DefaultWhisperConfig() MelConfig {
	return MelConfig{
		SampleRate:     16000,
		FrameLength:    400,
		HopLength:      160,
		FFTLength:      512,
		NumMelBins:     80,
		MelLowHz:       0.0,
		MelHighHz:      8000.0,
		LogFloor:       1e-10,
		PeriodicWindow: true,
	}
}

type melBand struct {
	start   int
	weights []float64
}

type melScratch struct {
	re  []float64
	im  []float64
	mag []float64
}

// MelExtractor computes row-major [numFrames x NumMelBins] log-mel spectrograms
// using a precomputed Hann window, radix-2 FFT, and triangular mel filterbank.
// Extract is safe for concurrent use across goroutines.
type MelExtractor struct {
	cfg       MelConfig
	numBins   int
	window    []float64
	bands     []melBand
	bitRev    []int
	twiddleRe []float64
	twiddleIm []float64
	scratch   sync.Pool
}

// NewMelExtractor validates cfg and precomputes the Hann window and mel filterbank.
func NewMelExtractor(cfg MelConfig) (*MelExtractor, error) {
	if cfg.SampleRate <= 0 {
		return nil, fmt.Errorf("audio: SampleRate must be positive, got %d", cfg.SampleRate)
	}
	if cfg.FrameLength <= 0 || cfg.HopLength <= 0 {
		return nil, fmt.Errorf("audio: FrameLength (%d) and HopLength (%d) must be positive", cfg.FrameLength, cfg.HopLength)
	}
	if cfg.FFTLength < 2 || cfg.FFTLength < cfg.FrameLength || (cfg.FFTLength&(cfg.FFTLength-1)) != 0 {
		return nil, fmt.Errorf("audio: FFTLength (%d) must be a power of 2 >= max(2, FrameLength=%d)", cfg.FFTLength, cfg.FrameLength)
	}
	if cfg.NumMelBins <= 0 {
		return nil, fmt.Errorf("audio: NumMelBins must be positive, got %d", cfg.NumMelBins)
	}
	if math.IsNaN(cfg.MelLowHz) || math.IsInf(cfg.MelLowHz, 0) || math.IsNaN(cfg.MelHighHz) || math.IsInf(cfg.MelHighHz, 0) {
		return nil, fmt.Errorf("audio: mel frequency bounds must be finite [%v, %v]", cfg.MelLowHz, cfg.MelHighHz)
	}
	nyquist := float64(cfg.SampleRate) / 2.0
	if cfg.MelHighHz <= 0 {
		cfg.MelHighHz = nyquist
	}
	if cfg.MelLowHz < 0 || cfg.MelHighHz <= cfg.MelLowHz || cfg.MelHighHz > nyquist {
		return nil, fmt.Errorf("audio: invalid mel frequency range [%v, %v] for Nyquist %v Hz", cfg.MelLowHz, cfg.MelHighHz, nyquist)
	}
	if math.IsNaN(cfg.LogFloor) || math.IsInf(cfg.LogFloor, 0) {
		return nil, fmt.Errorf("audio: LogFloor must be finite, got %v", cfg.LogFloor)
	}
	if cfg.LogFloor <= 0 {
		cfg.LogFloor = 1e-6
	}

	window := make([]float64, cfg.FrameLength)
	if cfg.FrameLength == 1 {
		window[0] = 1.0
	} else {
		denom := float64(cfg.FrameLength - 1)
		if cfg.PeriodicWindow {
			denom = float64(cfg.FrameLength)
		}
		for i := range cfg.FrameLength {
			window[i] = 0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(i)/denom))
		}
	}

	numBins := cfg.FFTLength/2 + 1
	bands := buildSparseMelBands(cfg.NumMelBins, numBins, cfg.SampleRate, cfg.MelLowHz, cfg.MelHighHz)
	bitRev := buildBitRevTable(cfg.FFTLength)
	twiddleRe, twiddleIm := buildTwiddleTables(cfg.FFTLength)

	m := &MelExtractor{
		cfg:       cfg,
		numBins:   numBins,
		window:    window,
		bands:     bands,
		bitRev:    bitRev,
		twiddleRe: twiddleRe,
		twiddleIm: twiddleIm,
	}
	m.scratch.New = func() any {
		return &melScratch{
			re:  make([]float64, cfg.FFTLength),
			im:  make([]float64, cfg.FFTLength),
			mag: make([]float64, numBins),
		}
	}
	return m, nil
}

// Config returns the normalized MelConfig used by the extractor.
func (m *MelExtractor) Config() MelConfig { return m.cfg }

// NumFrames returns the number of spectrogram frames produced from numSamples
// mono PCM samples, or 0 if numSamples < FrameLength.
func (m *MelExtractor) NumFrames(numSamples int) int {
	if m == nil || numSamples < m.cfg.FrameLength {
		return 0
	}
	return 1 + (numSamples-m.cfg.FrameLength)/m.cfg.HopLength
}

// ExtractInto computes the log-mel spectrogram for mono PCM samples directly
// into dst (which must have length >= NumFrames(len(samples)) * NumMelBins)
// and returns the number of frames written.
func (m *MelExtractor) ExtractInto(dst, samples []float32) (int, error) {
	if m == nil {
		return 0, fmt.Errorf("audio: nil MelExtractor")
	}
	numFrames := m.NumFrames(len(samples))
	if numFrames == 0 {
		return 0, nil
	}
	if numFrames > math.MaxInt/m.cfg.NumMelBins {
		return 0, fmt.Errorf("audio: spectrogram size overflows int (%d frames x %d bins)", numFrames, m.cfg.NumMelBins)
	}
	want := numFrames * m.cfg.NumMelBins
	if len(dst) < want {
		return 0, fmt.Errorf("audio: destination buffer length %d smaller than required %d (%d frames x %d bins)", len(dst), want, numFrames, m.cfg.NumMelBins)
	}

	sc := m.scratch.Get().(*melScratch)
	defer m.scratch.Put(sc)
	re, im, mag := sc.re, sc.im, sc.mag

	for f := range numFrames {
		start := f * m.cfg.HopLength
		clear(re)
		clear(im)
		for i := range m.cfg.FrameLength {
			re[m.bitRev[i]] = float64(samples[start+i]) * m.window[i]
		}

		m.fftRadix2(re, im)
		for b := range m.numBins {
			r, ii := re[b], im[b]
			mag[b] = math.Sqrt(r*r + ii*ii)
		}

		dstFrame := dst[f*m.cfg.NumMelBins:]
		for melIdx, band := range m.bands {
			var energy float64
			magSlice := mag[band.start:]
			for k, w := range band.weights {
				energy += w * magSlice[k]
			}
			dstFrame[melIdx] = float32(math.Log(energy + m.cfg.LogFloor))
		}
	}
	return numFrames, nil
}

// Extract computes the log-mel spectrogram for mono PCM samples. It returns
// a flat row-major [numFrames * NumMelBins] slice and the frame count.
func (m *MelExtractor) Extract(samples []float32) ([]float32, int) {
	numFrames := m.NumFrames(len(samples))
	if numFrames == 0 || numFrames > math.MaxInt/m.cfg.NumMelBins {
		return nil, 0
	}
	out := make([]float32, numFrames*m.cfg.NumMelBins)
	n, err := m.ExtractInto(out, samples)
	if err != nil {
		return nil, 0
	}
	return out, n
}

// MelSpectrogram validates cfg and computes a log-mel spectrogram in one call.
func MelSpectrogram(samples []float32, cfg MelConfig) ([]float32, int, error) {
	ex, err := NewMelExtractor(cfg)
	if err != nil {
		return nil, 0, err
	}
	feats, frames := ex.Extract(samples)
	return feats, frames, nil
}

func hzToMel(hz float64) float64 {
	return 2595.0 * math.Log10(1.0+hz/700.0)
}

func melToHz(mel float64) float64 {
	return 700.0 * (math.Pow(10.0, mel/2595.0) - 1.0)
}

func melWeight(f, left, center, right float64) float64 {
	switch {
	case f >= left && f <= center && center > left:
		return (f - left) / (center - left)
	case f > center && f <= right && right > center:
		return (right - f) / (right - center)
	default:
		return 0
	}
}

func buildSparseMelBands(numMels, numBins, sampleRate int, lowHz, highHz float64) []melBand {
	lowMel := hzToMel(lowHz)
	highMel := hzToMel(highHz)
	edgeHz := make([]float64, numMels+2)
	for i := range edgeHz {
		m := lowMel + (highMel-lowMel)*float64(i)/float64(numMels+1)
		edgeHz[i] = melToHz(m)
	}

	fftLen := (numBins - 1) * 2
	binHz := float64(sampleRate) / float64(fftLen)

	// Collect sparse weights into one contiguous buffer to minimize allocations
	// and keep active filter coefficients cache-local during Extract.
	bands := make([]melBand, numMels)
	starts := make([]int, numMels)
	ends := make([]int, numMels)
	totalNZ := 0
	for m := range numMels {
		left, center, right := edgeHz[m], edgeHz[m+1], edgeHz[m+2]
		first, last := numBins, -1
		for b := range numBins {
			if melWeight(float64(b)*binHz, left, center, right) != 0 {
				if b < first {
					first = b
				}
				last = b
			}
		}
		if last >= first {
			starts[m] = first
			ends[m] = last + 1
			totalNZ += ends[m] - first
		}
	}

	packed := make([]float64, 0, totalNZ)
	for m := range numMels {
		first, end := starts[m], ends[m]
		if end <= first {
			continue
		}
		left, center, right := edgeHz[m], edgeHz[m+1], edgeHz[m+2]
		off := len(packed)
		for b := first; b < end; b++ {
			packed = append(packed, melWeight(float64(b)*binHz, left, center, right))
		}
		bands[m] = melBand{
			start:   first,
			weights: packed[off:len(packed):len(packed)],
		}
	}
	return bands
}

func buildBitRevTable(n int) []int {
	logN := bits.TrailingZeros(uint(n))
	bitRev := make([]int, n)
	shift := bits.UintSize - logN
	for i := range n {
		bitRev[i] = int(bits.Reverse(uint(i)) >> shift)
	}
	return bitRev
}

func buildTwiddleTables(n int) (re, im []float64) {
	if n < 2 {
		return nil, nil
	}
	re = make([]float64, n-1)
	im = make([]float64, n-1)
	for stageLen := 2; stageLen <= n; stageLen <<= 1 {
		half := stageLen >> 1
		off := half - 1
		angleStep := -2.0 * math.Pi / float64(stageLen)
		for k := range half {
			angle := float64(k) * angleStep
			re[off+k] = math.Cos(angle)
			im[off+k] = math.Sin(angle)
		}
	}
	return re, im
}

func (m *MelExtractor) fftRadix2(re, im []float64) {
	n := len(re)
	for stageLen := 2; stageLen <= n; stageLen <<= 1 {
		half := stageLen >> 1
		off := half - 1
		twRe := m.twiddleRe[off : off+half : off+half]
		twIm := m.twiddleIm[off : off+half : off+half]
		for base := 0; base < n; base += stageLen {
			reEven := re[base : base+half : base+half]
			reOdd := re[base+half : base+stageLen : base+stageLen]
			imEven := im[base : base+half : base+half]
			imOdd := im[base+half : base+stageLen : base+stageLen]
			for k := range half {
				wRe := twRe[k]
				wIm := twIm[k]
				ro := reOdd[k]
				io := imOdd[k]
				tr := wRe*ro - wIm*io
				ti := wRe*io + wIm*ro

				reOdd[k] = reEven[k] - tr
				imOdd[k] = imEven[k] - ti
				reEven[k] += tr
				imEven[k] += ti
			}
		}
	}
}
