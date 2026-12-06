#!/usr/bin/env bash
# Build llama-server from llama.cpp b12980 with the patch in ../patches.
# Prerequisites: cmake, ninja, gcc/g++, curl, sha256sum, patch, and the CUDA toolkit in /usr/local/cuda.
# CUDA_ARCH: 89 for L4 / RTX 40 series (default), 86 for RTX 30 series.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORK_DIR="${1:-./llama_build_24gb}"
CUDA_ARCH="${CUDA_ARCH:-89}"
TAG="b12980"
TARBALL_NAME="llama.cpp-${TAG}.tar.gz"
SRC_URL="https://github.com/ggml-org/llama.cpp/archive/refs/tags/${TAG}.tar.gz"
TARBALL_SHA256="1c48b5f5d22247c6e7ae8c0e08c6963f55e44e063587e1846c0c5028f0e3398b"

export PATH="/usr/local/cuda/bin:${PATH}"
for tool in cmake ninja nvcc curl sha256sum patch; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "ERROR: required tool '${tool}' not found in PATH (${PATH})" >&2
        exit 1
    fi
done

mkdir -p "${WORK_DIR}"
TARBALL_PATH="${WORK_DIR}/${TARBALL_NAME}"
SRC_DIR="${WORK_DIR}/src"
PATCH_MARKER="${SRC_DIR}/.tensward_patches_applied"

if [ ! -f "${PATCH_MARKER}" ]; then
    if [ ! -f "${TARBALL_PATH}" ]; then
        echo "Downloading llama.cpp source (${TAG})..."
        curl -fsSL --retry 5 --retry-all-errors -o "${TARBALL_PATH}.tmp" "${SRC_URL}"
        mv "${TARBALL_PATH}.tmp" "${TARBALL_PATH}"
    fi
    echo "Verifying SHA256 checksum..."
    if ! echo "${TARBALL_SHA256}  ${TARBALL_PATH}" | sha256sum -c -; then
        rm -f "${TARBALL_PATH}"
        echo "ERROR: checksum mismatch; the download was removed. Run again." >&2
        exit 1
    fi

    rm -rf "${SRC_DIR}"
    mkdir -p "${SRC_DIR}"
    tar -xzf "${TARBALL_PATH}" --strip-components=1 -C "${SRC_DIR}"

    echo "Checking the patch (dry-run)..."
    patch --dry-run --forward -p1 -d "${SRC_DIR}" < "${ROOT_DIR}/patches/02_spec_max_concurrency.patch"

    echo "Applying the patch..."
    patch --forward -p1 -d "${SRC_DIR}" < "${ROOT_DIR}/patches/02_spec_max_concurrency.patch"
    touch "${PATCH_MARKER}"
fi

cmake -S "${SRC_DIR}" -B "${WORK_DIR}/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    -DCMAKE_CUDA_COMPILER="$(which nvcc)" \
    -DGGML_NATIVE=ON \
    -DGGML_OPENMP=ON \
    -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF \
    -DLLAMA_BUILD_NUMBER=12980 \
    -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF

cmake --build "${WORK_DIR}/build" --target llama-server -j "$(nproc)"
echo "Built: ${WORK_DIR}/build/bin/llama-server"
