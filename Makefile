VERSION ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo dev)
LDFLAGS := -s -w -X github.com/jadechip/gpudx/internal/app.Version=$(VERSION)
FIXTURES := testdata/vast-a100x2

.PHONY: build test vet lint cross demo clean install

build:            ## build ./gpudx for this machine
	CGO_ENABLED=0 go build -trimpath -ldflags "$(LDFLAGS)" -o gpudx ./cmd/gpudx

install:          ## install into $GOBIN / ~/go/bin
	CGO_ENABLED=0 go install -trimpath -ldflags "$(LDFLAGS)" ./cmd/gpudx

test:
	go test ./...

vet:
	go vet ./...

lint: vet
	@test -z "$$(gofmt -l .)" || (gofmt -l . && exit 1)

cross:            ## dist/gpudx_<os>_<arch> for Linux and macOS
	@mkdir -p dist
	@for os in linux darwin; do for arch in amd64 arm64; do \
	  echo "dist/gpudx_$${os}_$${arch}"; \
	  CGO_ENABLED=0 GOOS=$$os GOARCH=$$arch go build -trimpath -ldflags "$(LDFLAGS)" -o dist/gpudx_$${os}_$${arch} ./cmd/gpudx; \
	done; done

X4 := testdata/vast-a100x4

demo: build       ## ask every question against fixtures recorded on a 4× A100 box (no GPU needed)
	-GPUDX_FIXTURES=$(X4)/live-sigstop ./gpudx job --once
	-GPUDX_FIXTURES=$(X4)/live-sigstop ./gpudx hang
	-GPUDX_FIXTURES=$(X4)/live-sigstop ./gpudx rank 2
	-GPUDX_FIXTURES=$(X4)/comm ./gpudx comm
	-GPUDX_FIXTURES=$(X4)/prom-0726 ./gpudx around 07:26 $(X4)/logs/20261120-072337-drill.log
	-GPUDX_FIXTURES=$(X4)/prom-1022 ./gpudx progress $(X4)/logs/20261120-102041-drill.log
	-./gpudx hang --no-live $(X4)/fr-mismatch $(X4)/logs/20261120-102041-drill.log
	-GPUDX_FIXTURES=$(X4)/idle ./gpudx status

clean:
	rm -rf gpudx dist
