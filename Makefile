.PHONY: fix fmt build vet test test-integration test-e2e test-battery fuzz-battery bench lint tidy clean all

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
	go test -fuzz=FuzzParseModelMetadata -fuzztime=5s ./tests/battery
	go test -fuzz=FuzzReadAssociatedFilesBytes -fuzztime=5s ./tests/battery
	go test -fuzz=FuzzDecodeWAVBytes -fuzztime=5s ./tests/battery
	go test -fuzz=FuzzVisionPreprocessAndPostprocess -fuzztime=5s ./tests/battery

bench:
	go test -bench=. -benchmem ./...

lint:
	golangci-lint run ./...

tidy:
	go mod tidy

clean:
	go clean ./...
