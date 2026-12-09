package modelfetch

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"net/url"
	"path"
	"path/filepath"
	"strings"
)

const defaultHFBaseURL = "https://huggingface.co"

// ResolvedTarget holds the resolved remote URL, suggested filename, default
// collision-free cache subpath, and whether the host is Hugging Face.
type ResolvedTarget struct {
	URL           string
	Filename      string
	CacheRelPath  string
	IsHuggingFace bool
}

// ResolveModelIdentifier resolves a Hugging Face model reference
// ("owner/repo/.../model.tflite" or "hf:owner/repo/.../model.tflite") or a full
// http:// or https:// URL into a downloadable target.
func ResolveModelIdentifier(raw string) (ResolvedTarget, error) {
	return resolveModelIdentifier(raw, defaultHFBaseURL)
}

func resolveModelIdentifier(raw, hfBaseURL string) (ResolvedTarget, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return ResolvedTarget{}, fmt.Errorf("modelfetch: empty model identifier")
	}

	// 1. Direct HTTP/HTTPS URL.
	if strings.HasPrefix(raw, "http://") || strings.HasPrefix(raw, "https://") {
		parsed, err := url.Parse(raw)
		if err != nil || parsed.Host == "" {
			return ResolvedTarget{}, fmt.Errorf("modelfetch: invalid URL %q", raw)
		}
		filename := path.Base(parsed.Path)
		if filename == "" || filename == "/" || filename == "." || filename == ".." {
			filename = "model.tflite"
		}
		sum := sha256.Sum256([]byte(parsed.String()))
		prefix := hex.EncodeToString(sum[:8])
		hostDir := sanitizePathSegment(parsed.Hostname())
		if hostDir == "" {
			hostDir = "remote"
		}
		return ResolvedTarget{
			URL:           parsed.String(),
			Filename:      filename,
			CacheRelPath:  filepath.Join("url", hostDir, prefix+"-"+filename),
			IsHuggingFace: isHuggingFaceHost(parsed.Hostname()),
		}, nil
	}

	// 2. Hugging Face reference: [hf:]owner/repo/.../model.tflite
	clean := strings.TrimPrefix(raw, "hf:")
	if strings.Contains(clean, `\`) || strings.HasPrefix(clean, "/") || strings.HasPrefix(clean, ".") {
		return ResolvedTarget{}, fmt.Errorf("modelfetch: invalid model reference %q (expected owner/repo/model.tflite or http(s):// URL)", raw)
	}

	parts := strings.Split(clean, "/")
	if len(parts) < 3 {
		return ResolvedTarget{}, fmt.Errorf("modelfetch: invalid model reference %q (expected owner/repo/model.tflite or http(s):// URL)", raw)
	}
	for _, seg := range parts {
		if seg == "" || seg == "." || seg == ".." {
			return ResolvedTarget{}, fmt.Errorf("modelfetch: invalid model reference %q", raw)
		}
	}

	owner := parts[0]
	repo := parts[1]
	relParts := parts[2:]
	filename := relParts[len(relParts)-1]
	if !strings.HasSuffix(strings.ToLower(filename), ".tflite") {
		return ResolvedTarget{}, fmt.Errorf("modelfetch: Hugging Face reference %q must end with .tflite (or pass a full http(s):// URL)", raw)
	}

	relSlash := strings.Join(relParts, "/")
	base := strings.TrimRight(hfBaseURL, "/")
	cacheElems := make([]string, 0, 3+len(relParts))
	cacheElems = append(cacheElems, "hf", owner, repo)
	cacheElems = append(cacheElems, relParts...)

	return ResolvedTarget{
		URL:           fmt.Sprintf("%s/%s/%s/resolve/main/%s", base, owner, repo, relSlash),
		Filename:      filename,
		CacheRelPath:  filepath.Join(cacheElems...),
		IsHuggingFace: true,
	}, nil
}

func isHuggingFaceHost(host string) bool {
	h := strings.ToLower(host)
	return h == "huggingface.co" || strings.HasSuffix(h, ".huggingface.co")
}

func sanitizePathSegment(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	var b strings.Builder
	b.Grow(len(s))
	for i := range len(s) {
		ch := s[i]
		if (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '.' || ch == '-' || ch == '_' {
			b.WriteByte(ch)
		} else {
			b.WriteByte('_')
		}
	}
	out := strings.Trim(b.String(), ".")
	if out == "" || out == ".." {
		return ""
	}
	return out
}
