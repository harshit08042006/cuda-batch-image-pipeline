#!/usr/bin/env bash
# Collects the proof-of-execution artifacts into proof_of_execution.tar.gz:
# logs, the per-image CSV, before/after montages (PNG if Pillow is present),
# every stage for a few sample images, and a manifest of all output files.
set -euo pipefail
cd "$(dirname "$0")/.."
OUTPUT_DIR="${1:-output}"

# Optional PPM/PGM -> PNG conversion so the images open anywhere.
if python3 -c "import PIL" 2>/dev/null; then
  python3 - "${OUTPUT_DIR}/before_after" <<'PY'
import glob, os, sys
from PIL import Image
for path in glob.glob(os.path.join(sys.argv[1], "*.ppm")):
    Image.open(path).save(os.path.splitext(path)[0] + ".png")
PY
fi

# A handful of samples with every stage (small, committed to the repo).
SAMPLE_DIR="${OUTPUT_DIR}/samples"
rm -rf "${SAMPLE_DIR}"
mkdir -p "${SAMPLE_DIR}"
for stem in 4_1_03 4_2_03 7_1_01 1_5_01 boat_512 house; do
  for input in data/input/${stem}.p?m; do
    [[ -f "${input}" ]] && cp "${input}" "${SAMPLE_DIR}/${stem}_0_input.${input##*.}"
  done
  i=1
  for stage in gray blur edges binary equalized; do
    if [[ -f "${OUTPUT_DIR}/${stage}/${stem}.pgm" ]]; then
      cp "${OUTPUT_DIR}/${stage}/${stem}.pgm" \
         "${SAMPLE_DIR}/${stem}_${i}_${stage}.pgm"
    fi
    i=$((i + 1))
  done
done

# Manifest proving every image produced every stage.
find "${OUTPUT_DIR}" -type f \( -name '*.pgm' -o -name '*.ppm' \) \
  -not -path "${SAMPLE_DIR}/*" | sort > "${OUTPUT_DIR}/output_manifest.txt"
echo "$(wc -l < "${OUTPUT_DIR}/output_manifest.txt") output images listed in" \
     "${OUTPUT_DIR}/output_manifest.txt"

tar -czf proof_of_execution.tar.gz \
  "${OUTPUT_DIR}/logs" "${OUTPUT_DIR}/results.csv" \
  "${OUTPUT_DIR}/before_after" "${SAMPLE_DIR}" \
  "${OUTPUT_DIR}/output_manifest.txt"
echo "Created proof_of_execution.tar.gz ($(du -h proof_of_execution.tar.gz | cut -f1))"
