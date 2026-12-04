#!/bin/sh
# Install gpudx: curl -fsSL https://raw.githubusercontent.com/jadechip/gpudx/main/install.sh | sh
#
# Environment:
#   GPUDX_VERSION   release tag to install (default: latest)
#   GPUDX_BIN_DIR   install directory (default: /usr/local/bin if writable, else ~/.local/bin)
set -eu

REPO="jadechip/gpudx"
VERSION="${GPUDX_VERSION:-latest}"

say() { printf '\033[1;35mgpudx\033[0m %s\n' "$*"; }
die() { printf '\033[1;31merror\033[0m %s\n' "$*" >&2; exit 1; }

os=$(uname -s | tr '[:upper:]' '[:lower:]')
case "$os" in linux|darwin) ;; *) die "unsupported OS: $os" ;; esac
arch=$(uname -m)
case "$arch" in
  x86_64|amd64) arch=amd64 ;;
  aarch64|arm64) arch=arm64 ;;
  *) die "unsupported architecture: $arch" ;;
esac

if [ -n "${GPUDX_BIN_DIR:-}" ]; then
  bin_dir=$GPUDX_BIN_DIR
elif [ -w /usr/local/bin ]; then
  bin_dir=/usr/local/bin
else
  bin_dir="$HOME/.local/bin"
fi
mkdir -p "$bin_dir"

if [ "$VERSION" = "latest" ]; then
  url="https://github.com/$REPO/releases/latest/download/gpudx_${os}_${arch}.tar.gz"
else
  url="https://github.com/$REPO/releases/download/$VERSION/gpudx_${os}_${arch}.tar.gz"
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
say "downloading $url"
if command -v curl >/dev/null 2>&1; then
  curl -fsSL "$url" -o "$tmp/gpudx.tgz" || die "download failed (no release for ${os}/${arch}?). Alternative: go install github.com/$REPO/cmd/gpudx@latest"
elif command -v wget >/dev/null 2>&1; then
  wget -qO "$tmp/gpudx.tgz" "$url" || die "download failed. Alternative: go install github.com/$REPO/cmd/gpudx@latest"
else
  die "need curl or wget"
fi
tar -xzf "$tmp/gpudx.tgz" -C "$tmp"
install -m 0755 "$tmp/gpudx" "$bin_dir/gpudx"
say "installed $("$bin_dir/gpudx" --version 2>/dev/null || echo gpudx) to $bin_dir/gpudx"

case ":$PATH:" in *":$bin_dir:"*) ;; *) say "add $bin_dir to your PATH" ;; esac
say "next: gpudx doctor   (checks this node and tells you what to install)"
