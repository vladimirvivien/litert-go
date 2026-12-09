package battery_test

import (
	"bytes"
	"os/exec"
	"strconv"
	"strings"
	"testing"
)

// TestBatteryStreamingVideoCLIs builds and executes examples/video-frames and
// examples/video-annotate using synthetic raw RGB24 frame streams piped over
// stdin/stdout (no external ffmpeg dependency required).
func TestBatteryStreamingVideoCLIs(t *testing.T) {
	libDir := requireBatteryRuntime(t)
	assertNoLeakedHandles(t)

	clsModel := downloadModel(t, modelMobileNetV1)
	detModel := downloadModel(t, modelEfficientDetLite0)
	root := repoRoot(t)

	t.Run("video-frames", func(t *testing.T) {
		binPath := buildExampleBinary(t, "examples/video-frames")
		cmd := exec.CommandContext(t.Context(), binPath,
			"-lib", libDir,
			"-model", clsModel,
			"-width", "160",
			"-height", "120",
			"-frames", "12",
		)
		cmd.Dir = root
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("video-frames failed: %v\n%s", err, string(out))
		}
		text := string(out)
		if !strings.Contains(text, "Processed 12 frames") || !strings.Contains(text, "FPS") {
			t.Fatalf("unexpected video-frames output:\n%s", text)
		}
	})

	t.Run("video-annotate_raw_rgb24_pipe", func(t *testing.T) {
		binPath := buildExampleBinary(t, "examples/video-annotate")
		const (
			w         = 160
			h         = 120
			numFrames = 5
			rgbSize   = w * h * 3
			rgbaSize  = w * h * 4
		)

		inStream := make([]byte, numFrames*rgbSize)
		for f := range numFrames {
			frame := inStream[f*rgbSize : (f+1)*rgbSize]
			for y := range h {
				for x := range w {
					off := (y*w + x) * 3
					frame[off] = byte((x*2 + f*29) % 256)
					frame[off+1] = byte((y*2 + f*17) % 256)
					frame[off+2] = byte((x + y + f*41) % 256)
				}
			}
		}

		var stdout, stderr bytes.Buffer
		cmd := exec.CommandContext(t.Context(), binPath,
			"-lib", libDir,
			"-model", detModel,
			"-width", strconv.Itoa(w),
			"-height", strconv.Itoa(h),
			"-threshold", "0.10",
		)
		cmd.Dir = root
		cmd.Stdin = bytes.NewReader(inStream)
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			t.Fatalf("video-annotate failed: %v\nstderr:\n%s", err, stderr.String())
		}

		wantBytes := numFrames * rgbaSize
		if stdout.Len() != wantBytes {
			t.Fatalf("video-annotate stdout bytes = %d, want %d (stderr:\n%s)", stdout.Len(), wantBytes, stderr.String())
		}
		if !strings.Contains(stderr.String(), "Annotated 5 frames (160x120") {
			t.Fatalf("unexpected video-annotate stderr:\n%s", stderr.String())
		}

		outBytes := stdout.Bytes()
		for i := 3; i < len(outBytes); i += 4 {
			if outBytes[i] != 255 {
				t.Fatalf("RGBA alpha at byte %d = %d, want 255", i, outBytes[i])
			}
		}

		// Verify truncated partial frame input fails cleanly instead of hanging.
		var truncErrBuf bytes.Buffer
		truncCmd := exec.CommandContext(t.Context(), binPath,
			"-lib", libDir,
			"-model", detModel,
			"-width", strconv.Itoa(w),
			"-height", strconv.Itoa(h),
		)
		truncCmd.Dir = root
		truncCmd.Stdin = bytes.NewReader(inStream[:rgbSize-17])
		truncCmd.Stderr = &truncErrBuf
		if err := truncCmd.Run(); err == nil {
			t.Fatalf("expected non-zero exit on truncated RGB24 frame, got nil (stderr=%q)", truncErrBuf.String())
		}
		if !strings.Contains(truncErrBuf.String(), "read frame") {
			t.Fatalf("expected 'read frame' diagnostic on truncated stream, got %q", truncErrBuf.String())
		}
	})
}
