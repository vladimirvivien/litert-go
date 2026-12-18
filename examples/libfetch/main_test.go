package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
)

func TestParseCLI(t *testing.T) {
	tests := []struct {
		name        string
		args        []string
		wantTarget  string
		wantGPU     bool
		wantVendors []libfetch.Vendor
		wantSHA     string
		wantErr     bool
	}{
		{
			name:       "defaults",
			args:       nil,
			wantTarget: libfetch.LatestVersion,
			wantGPU:    true,
		},
		{
			name:       "core only",
			args:       []string{"-version", "2.5.0", "-gpu=false"},
			wantTarget: "2.5.0",
			wantGPU:    false,
		},
		{
			name:        "repeatable vendors",
			args:        []string{"-vendor", "nvidia", "-vendor", "intel_openvino"},
			wantTarget:  libfetch.LatestVersion,
			wantGPU:     true,
			wantVendors: []libfetch.Vendor{libfetch.VendorNvidia, libfetch.VendorIntelOpenVINO},
		},
		{
			name:        "comma separated vendors with aliases",
			args:        []string{"-vendor", "qnn,mtk,google-tensor,applecoreai"},
			wantTarget:  libfetch.LatestVersion,
			wantGPU:     true,
			wantVendors: []libfetch.Vendor{libfetch.VendorQualcomm, libfetch.VendorMediaTek, libfetch.VendorGoogleTensor, libfetch.VendorAppleCoreAI},
		},
		{
			name:        "vendor all",
			args:        []string{"-vendor", "all"},
			wantTarget:  libfetch.LatestVersion,
			wantGPU:     true,
			wantVendors: []libfetch.Vendor{libfetch.VendorAll},
		},
		{
			name:       "url with sha256",
			args:       []string{"-url", "https://example.com/litert.tar.gz", "-sha256", strings.Repeat("a", 64)},
			wantTarget: "https://example.com/litert.tar.gz",
			wantGPU:    true,
			wantSHA:    strings.Repeat("a", 64),
		},
		{
			name:    "invalid vendor",
			args:    []string{"-vendor", "bogus"},
			wantErr: true,
		},
		{
			name:    "empty vendor segment",
			args:    []string{"-vendor", "nvidia,"},
			wantErr: true,
		},
		{
			name:    "vendor with url rejected",
			args:    []string{"-url", "https://example.com/litert.tar.gz", "-vendor", "nvidia"},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := parseCLI(tc.args)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("parseCLI(%v) expected error, got nil", tc.args)
				}
				return
			}
			if err != nil {
				t.Fatalf("parseCLI(%v) unexpected error: %v", tc.args, err)
			}
			if cfg.target != tc.wantTarget {
				t.Errorf("target = %q, want %q", cfg.target, tc.wantTarget)
			}
			if cfg.gpu != tc.wantGPU {
				t.Errorf("gpu = %v, want %v", cfg.gpu, tc.wantGPU)
			}
			if !slices.Equal(cfg.vendors, tc.wantVendors) {
				t.Errorf("vendors = %v, want %v", cfg.vendors, tc.wantVendors)
			}
			if cfg.sha256Hex != tc.wantSHA {
				t.Errorf("sha256Hex = %q, want %q", cfg.sha256Hex, tc.wantSHA)
			}
		})
	}
}
