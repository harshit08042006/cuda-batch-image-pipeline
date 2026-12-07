#!/usr/bin/env bash
# Re-creates data/input from the USC-SIPI image database.
# The converted images are already committed, so this is only needed if
# data/input was deleted. Requires curl, tar, python3 and Pillow.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp_dir="$(mktemp -d)"
trap 'rm -rf "${tmp_dir}"' EXIT
for volume in textures misc; do
  echo "Downloading SIPI volume '${volume}'..."
  curl -sSL -o "${tmp_dir}/${volume}.tar.gz" \
    "https://sipi.usc.edu/database/${volume}.tar.gz"
  mkdir -p "${tmp_dir}/${volume}"
  tar -xzf "${tmp_dir}/${volume}.tar.gz" -C "${tmp_dir}/${volume}"
done
python3 scripts/convert_to_pnm.py "${tmp_dir}/textures" "${tmp_dir}/misc" \
  data/input
