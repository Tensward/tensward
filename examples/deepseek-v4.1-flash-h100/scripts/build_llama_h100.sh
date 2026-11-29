#!/usr/bin/env bash
# Build native H100 (sm_90) llama-server from Unsloth b12823-mix-034de92 with both patches.
# Prerequisites: cmake, ninja, gcc/g++, curl, sha256sum, patch, and CUDA toolkit in /usr/local/cuda.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORK_DIR="${1:-./llama_build_h100}"
CUDA_ARCH="${CUDA_ARCH:-90}"
MIX_TAG="b12823-mix-034de92"
TARBALL_NAME="llama.cpp-source-${MIX_TAG}.tar.gz"
SRC_URL="https://github.com/unslothai/llama.cpp/releases/download/${MIX_TAG}/${TARBALL_NAME}"
TARBALL_SHA256="3815cb8853e9731009da5414c0168b2262d8240604a345912a44ac56f4443b6d"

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
        echo "Downloading llama.cpp source (${MIX_TAG})..."
        curl -fsSL -o "${TARBALL_PATH}.tmp" "${SRC_URL}"
        mv "${TARBALL_PATH}.tmp" "${TARBALL_PATH}"
    fi
    echo "Verifying SHA256 checksum..."
    echo "${TARBALL_SHA256}  ${TARBALL_PATH}" | sha256sum -c -

    rm -rf "${SRC_DIR}"
    mkdir -p "${SRC_DIR}"
    tar -xzf "${TARBALL_PATH}" --strip-components=1 -C "${SRC_DIR}"

    echo "Checking patches (dry-run)..."
    patch --dry-run --forward -p1 -d "${SRC_DIR}" < "${ROOT_DIR}/patches/01_decode_fast.patch"
    patch --dry-run --forward -p1 -d "${SRC_DIR}" < "${ROOT_DIR}/patches/02_spec_max_concurrency.patch"

    echo "Applying patches..."
    patch --forward -p1 -d "${SRC_DIR}" < "${ROOT_DIR}/patches/01_decode_fast.patch"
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
    -DLLAMA_BUILD_NUMBER=12823 \
    -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF

cmake --build "${WORK_DIR}/build" --target llama-server -j "$(nproc)"
echo "Built: ${WORK_DIR}/build/bin/llama-server"
