.PHONY: fix fmt build vet test test-integration test-e2e test-battery fuzz-battery vulncheck depcheck bench lint tidy clean all

# Default target: CI-equivalent local verification.
all: fix fmt build vet test lint

fix:
	go fix ./...

fmt:
	go fmt ./...

build:
	go build ./...

vet:
	go vet ./...

test:
	go test -race ./...

test-integration:
	go test -race -tags=integration ./...

test-e2e:
	LITERT_E2E=1 go test -tags litertprofile -race -v -count=1 ./tests/e2e/...

test-battery:
	LITERT_BATTERY=1 go test -tags litertprofile -race -v -count=1 ./tests/battery/...

fuzz-battery:
	go test -fuzz='^FuzzCAPILayoutAndCodecs$$' -fuzztime=5s ./internal/capi
	go test -fuzz='^FuzzStringTensorCodec$$' -fuzztime=5s ./pkg/litert
	go test -fuzz='^FuzzOptionsTOML$$' -fuzztime=5s ./pkg/litert
	go test -fuzz='^FuzzParseModelMetadata$$' -fuzztime=5s ./tests/battery
	go test -fuzz='^FuzzParseDetectorMetadata$$' -fuzztime=5s ./tests/battery
	go test -fuzz='^FuzzReadAssociatedFilesBytes$$' -fuzztime=5s ./tests/battery
	go test -fuzz='^FuzzDecodeWAVBytes$$' -fuzztime=5s ./tests/battery
	go test -fuzz='^FuzzVisionPreprocessAndPostprocess$$' -fuzztime=5s ./tests/battery
	go test -fuzz='^FuzzVisionRawVideoAdapters$$' -fuzztime=5s ./tests/battery

vulncheck:
	go run golang.org/x/vuln/cmd/govulncheck@latest ./...

depcheck:
	@go_dir=$$(grep -E '^go ' go.mod | tr -d '\r'); \
	test "$$go_dir" = "$$(printf '%s' "$$go_dir" | grep -E '^go [0-9]+\.[0-9]+$$')" || { echo "invalid go directive: $$go_dir"; exit 1; }; \
	direct=$$(go list -m -f '{{if and (not .Main) (not .Indirect)}}{{.Path}}{{end}}' all | awk 'NF{gsub(/\r/,""); print}' | sort); \
	expected=$$(printf '%s\n' 'github.com/ebitengine/purego' 'github.com/jupiterrider/ffi'); \
	test "$$direct" = "$$expected" || { echo "unexpected direct deps: $$direct"; exit 1; }

bench:
	go test -bench=. -benchmem ./...

lint:
	golangci-lint run ./...

tidy:
	go mod tidy

clean:
	go clean ./...
