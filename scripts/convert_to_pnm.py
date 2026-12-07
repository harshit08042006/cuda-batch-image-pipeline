"""Convert SIPI TIFF files into binary PGM (gray) / PPM (RGB)."""
import glob
import os
import sys

from PIL import Image

src_dirs, out_dir = sys.argv[1:-1], sys.argv[-1]
os.makedirs(out_dir, exist_ok=True)
count = 0
for d in src_dirs:
    for path in sorted(glob.glob(os.path.join(d, "**", "*.tif*"), recursive=True)):
        im = Image.open(path)
        im = im.convert("L") if im.mode in ("L", "1", "P", "I;16") else im.convert("RGB")
        stem = os.path.splitext(os.path.basename(path))[0].replace(".", "_")
        ext = ".pgm" if im.mode == "L" else ".ppm"
        im.save(os.path.join(out_dir, stem + ext))
        count += 1
print("converted", count, "images into", out_dir)
