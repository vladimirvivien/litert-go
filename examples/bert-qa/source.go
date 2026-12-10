package main

import (
	"context"
	"fmt"
	"html"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
	"unicode"
)

const (
	maxSourceBytes = 5 << 20 // 5 MiB cap for document loading
	httpTimeout    = 30 * time.Second
)

// isHTTPURL reports whether src starts with an http:// or https:// scheme.
func isHTTPURL(src string) bool {
	lower := strings.ToLower(src)
	return strings.HasPrefix(lower, "http://") || strings.HasPrefix(lower, "https://")
}

// loadSource reads plain text from a local file path or HTTP/HTTPS URL,
// stripping HTML markup when present and normalizing whitespace.
func loadSource(ctx context.Context, src string) (string, error) {
	src = strings.TrimSpace(src)
	if src == "" {
		return "", fmt.Errorf("empty document source")
	}

	var (
		text string
		err  error
	)
	if isHTTPURL(src) {
		text, err = loadHTTP(ctx, &http.Client{Timeout: httpTimeout}, src)
	} else {
		text, err = loadLocalFile(src)
	}
	if err != nil {
		return "", err
	}
	if text == "" {
		return "", fmt.Errorf("source %q produced no readable text", src)
	}
	return text, nil
}

// loadHTTP fetches rawURL with client under a 5 MiB body cap, returning
// extracted visible text for HTML responses or whitespace-normalized text.
func loadHTTP(ctx context.Context, client *http.Client, rawURL string) (string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, http.NoBody)
	if err != nil {
		return "", fmt.Errorf("build request for %q: %w", rawURL, err)
	}
	req.Header.Set("User-Agent", "litert-go-bert-qa/1.0")
	req.Header.Set("Accept", "text/plain, text/html;q=0.9, */*;q=0.1")

	resp, err := client.Do(req)
	if err != nil {
		return "", fmt.Errorf("fetch %s: %w", rawURL, err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		return "", fmt.Errorf("fetch %s: HTTP %s", rawURL, resp.Status)
	}

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxSourceBytes+1))
	if err != nil {
		return "", fmt.Errorf("read %s: %w", rawURL, err)
	}
	if len(body) > maxSourceBytes {
		return "", fmt.Errorf("fetch %s: response exceeds %d bytes", rawURL, maxSourceBytes)
	}

	ct := strings.ToLower(resp.Header.Get("Content-Type"))
	if strings.Contains(ct, "html") || looksLikeHTML(body) {
		return extractTextFromHTML(string(body)), nil
	}
	return normalizeWhitespace(string(body)), nil
}

// loadLocalFile reads a local text or HTML file from disk, stripping HTML tags
// when detected by file extension or content prefix.
func loadLocalFile(path string) (string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", fmt.Errorf("read %s: %w", path, err)
	}
	ext := strings.ToLower(filepath.Ext(path))
	if ext == ".html" || ext == ".htm" || looksLikeHTML(raw) {
		return extractTextFromHTML(string(raw)), nil
	}
	return normalizeWhitespace(string(raw)), nil
}

// looksLikeHTML inspects up to the first 1 KiB of raw for common HTML document
// opening tags (<!doctype html, <html, <head, <body).
func looksLikeHTML(raw []byte) bool {
	if len(raw) > 1024 {
		raw = raw[:1024]
	}
	head := strings.ToLower(strings.TrimSpace(string(raw)))
	return strings.HasPrefix(head, "<!doctype html") ||
		strings.HasPrefix(head, "<html") ||
		strings.HasPrefix(head, "<head") ||
		strings.HasPrefix(head, "<body")
}

// extractTextFromHTML strips HTML comments, raw non-content blocks (script,
// style, noscript, svg), and markup tags, unescapes HTML entities, and
// collapses whitespace into single spaces.
func extractTextFromHTML(raw string) string {
	var b strings.Builder
	b.Grow(len(raw))

	for i := 0; i < len(raw); {
		if raw[i] != '<' || !isHTMLTagStart(raw, i) {
			b.WriteByte(raw[i])
			i++
			continue
		}
		if strings.HasPrefix(raw[i:], "<!--") {
			end := strings.Index(raw[i+4:], "-->")
			if end < 0 {
				break
			}
			i = i + 4 + end + 3
			b.WriteByte(' ')
			continue
		}
		gt := findTagEnd(raw, i+1)
		if gt < 0 {
			break
		}
		tagContent := raw[i+1 : gt]
		selfClosing := strings.HasSuffix(strings.TrimSpace(tagContent), "/")
		tagName := parseTagName(tagContent)
		i = gt + 1
		if !selfClosing && isRawHTMLBlock(tagName) {
			i = skipUntilClosingTag(raw, i, tagName)
		}
		b.WriteByte(' ')
	}

	return normalizeWhitespace(html.UnescapeString(b.String()))
}

// isHTMLTagStart reports whether raw[idx] ('<') begins a tag, closing tag,
// comment/doctype declaration, or processing instruction.
func isHTMLTagStart(raw string, idx int) bool {
	if idx+1 >= len(raw) {
		return false
	}
	next := raw[idx+1]
	return next == '/' || next == '!' || next == '?' || isASCIILetter(next)
}

// isASCIILetter reports whether c is an ASCII uppercase or lowercase letter.
func isASCIILetter(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
}

// findTagEnd returns the index of the closing '>' starting at start while
// ignoring '>' characters inside single- or double-quoted attribute values.
func findTagEnd(raw string, start int) int {
	var quote byte
	for i := start; i < len(raw); i++ {
		c := raw[i]
		if quote != 0 {
			if c == quote {
				quote = 0
			}
			continue
		}
		if c == '\'' || c == '"' {
			quote = c
			continue
		}
		if c == '>' {
			return i
		}
	}
	return -1
}

// parseTagName extracts the lowercased ASCII opening tag name from the
// interior of an HTML tag, returning "" for closing tags or declarations.
func parseTagName(tagContent string) string {
	s := strings.TrimSpace(tagContent)
	if s == "" || s[0] == '/' || s[0] == '!' || s[0] == '?' {
		return ""
	}
	end := 0
	for end < len(s) && isASCIILetter(s[end]) {
		end++
	}
	return strings.ToLower(s[:end])
}

// isRawHTMLBlock reports whether tag encloses non-prose content whose body
// should be discarded until its matching closing tag.
func isRawHTMLBlock(tag string) bool {
	switch tag {
	case "script", "style", "noscript", "svg":
		return true
	default:
		return false
	}
}

// skipUntilClosingTag advances pos past the matching </tag> delimiter
// (case-insensitive), or returns len(raw) if unclosed.
func skipUntilClosingTag(raw string, pos int, tag string) int {
	target := "</" + tag
	for pos < len(raw) {
		rel := strings.IndexByte(raw[pos:], '<')
		if rel < 0 {
			return len(raw)
		}
		cand := pos + rel
		if len(raw)-cand >= len(target) && strings.EqualFold(raw[cand:cand+len(target)], target) {
			after := cand + len(target)
			if after < len(raw) && (raw[after] == '>' || raw[after] == ' ' || raw[after] == '\t' || raw[after] == '\n' || raw[after] == '\r') {
				gt := strings.IndexByte(raw[after:], '>')
				if gt < 0 {
					return len(raw)
				}
				return after + gt + 1
			}
		}
		pos = cand + 1
	}
	return len(raw)
}

// normalizeWhitespace strips BOM and non-space control characters and
// collapses consecutive Unicode whitespace runs into single ASCII spaces.
func normalizeWhitespace(s string) string {
	var b strings.Builder
	b.Grow(len(s))

	needSpace := false
	hasText := false
	for _, r := range s {
		if r == '\ufeff' || unicode.IsControl(r) && !unicode.IsSpace(r) {
			continue
		}
		if unicode.IsSpace(r) {
			if hasText {
				needSpace = true
			}
			continue
		}
		if needSpace {
			b.WriteByte(' ')
			needSpace = false
		}
		b.WriteRune(r)
		hasText = true
	}
	return b.String()
}
