#!/usr/bin/env bash
# Builds the project, runs it over the whole dataset three times and packages
# the proof-of-execution artifacts.
#
#   ./run.sh                     defaults: data/input -> output
#   ./run.sh <input_dir> <output_dir> [extra flags for the main run]
#
# Logs go to <output_dir>/logs/, and proof_of_execution.tar.gz is created in
# the project root.
set -euo pipefail
cd "$(dirname "$0")"

INPUT_DIR="${1:-data/input}"
OUTPUT_DIR="${2:-output}"
shift $(( $# > 2 ? 2 : $# ))
BIN=bin/batch_image_pipeline
LOG_DIR="${OUTPUT_DIR}/logs"
mkdir -p "${LOG_DIR}"

if [[ ! -x "${BIN}" ]]; then
  : > "${LOG_DIR}/build_log.txt"
  # Try NPP + C++17 first, then C++14 (CUDA 10.x), then custom kernels only.
  for config in "USE_NPP=1 CXXSTD=c++17" "USE_NPP=1 CXXSTD=c++14" \
                "USE_NPP=0 CXXSTD=c++17" "USE_NPP=0 CXXSTD=c++14"; do
    echo "== Building with ${config}" | tee -a "${LOG_DIR}/build_log.txt"
    # shellcheck disable=SC2086
    if make ${config} 2>&1 | tee -a "${LOG_DIR}/build_log.txt"; then
      break
    fi
  done
  [[ -x "${BIN}" ]] || { echo "Build failed, see ${LOG_DIR}/build_log.txt"; exit 1; }
fi

{
  echo "Run started: $(date -u '+%Y-%m-%d %H:%M:%S UTC') on $(hostname)"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv \
    2>/dev/null || echo "nvidia-smi not available"
  nvcc --version 2>/dev/null | tail -n 2 || true
} | tee "${LOG_DIR}/environment.txt"

echo "== Run 1: full pipeline (NPP + custom kernels) on every image, verified"
"${BIN}" --input "${INPUT_DIR}" --output "${OUTPUT_DIR}" --verify "$@" \
  | tee "${LOG_DIR}/run_main_npp_verify.txt"

echo "== Run 2: custom CUDA kernels only (--no-npp), verified, no files saved"
"${BIN}" --input "${INPUT_DIR}" --output "${OUTPUT_DIR}/no_npp" --no-npp \
  --verify --save none --montages 0 \
  | tee "${LOG_DIR}/run_custom_kernels_verify.txt"

echo "== Run 3: throughput benchmark, 5 passes over the batch"
"${BIN}" --input "${INPUT_DIR}" --output "${OUTPUT_DIR}/benchmark" --repeat 5 \
  --save none --montages 0 --quiet \
  | tee "${LOG_DIR}/run_benchmark_repeat5.txt"

scripts/package_artifacts.sh "${OUTPUT_DIR}"
