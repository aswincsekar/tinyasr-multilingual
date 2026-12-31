#!/usr/bin/env bash
set -euo pipefail

# Clone upstream Telegram TinyASR Rust runtime, apply our streaming EOU tail-flush +
# native acoustic LID scoring patch, and compile libtinyasr.{dylib,so}.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TINYASR_DIR="${ROOT_DIR}/third_party/tinyasr"
PATCH_FILE="${ROOT_DIR}/patches/tinyasr_rust_streaming_and_lid.patch"

mkdir -p "${ROOT_DIR}/third_party"
if [ ! -d "${TINYASR_DIR}" ]; then
  echo "[setup] Cloning dkaraush/tinyasr..."
  git clone https://github.com/dkaraush/tinyasr.git "${TINYASR_DIR}"
fi

cd "${TINYASR_DIR}"
git fetch --depth 1 origin c2e03f2 2>/dev/null || true
git checkout --detach c2e03f2 2>/dev/null || true

if git apply --reverse --check "${PATCH_FILE}" 2>/dev/null; then
  echo "[setup] Patch already applied."
else
  echo "[setup] Applying ${PATCH_FILE}..."
  git apply "${PATCH_FILE}"
fi

echo "[setup] Building release cdylib with cargo..."
cargo build --release

echo "[setup] Done! Built library in ${TINYASR_DIR}/target/release/"
ls -lh "${TINYASR_DIR}"/target/release/libtinyasr.* 2>/dev/null || true
