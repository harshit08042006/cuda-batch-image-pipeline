# GPU Batch Image Pipeline with CUDA NPP and Custom Kernels

This program runs a five-stage image-processing pipeline on the GPU over a whole directory of images. It processes the **103 images of the USC-SIPI *Textures* and *Miscellaneous* volumes** (46 megapixels in total: 28 images are 1024×1024, the others 256×256 or 512×512, gray and RGB). The pipeline combines **NVIDIA NPP** library calls with **hand-written CUDA kernels**. Each result is checked pixel by pixel against a CPU reference implementation.

```
               NPP (or custom kernel)     NPP (or custom kernel)    custom kernel           custom kernel
 input (PGM/PPM) ──► RGB→gray ──────────► 5×5 Gaussian blur ───────► Sobel magnitude ──────► threshold ──► binary edge map
                       │
                       └──► histogram equalization (3 custom kernels: shared-memory histogram ─► prefix-scan LUT ─► LUT apply)
```

| Stage | Output folder | GPU implementation |
|---|---|---|
| 1. Gray conversion (RGB inputs only) | `output/gray/` | `nppiRGBToGray_8u_C3C1R_Ctx` (NPP), or `RgbToGrayKernel` with `--no-npp` |
| 2. 5×5 Gaussian blur | `output/blur/` | `nppiFilterGaussBorder_8u_C1R_Ctx` (NPP, replicate border), or `Gaussian5x5Kernel` with `--no-npp` |
| 3. Sobel gradient magnitude | `output/edges/` | `SobelMagnitudeKernel` (custom) |
| 4. Binary edge map | `output/binary/` | `ThresholdKernel` (custom) |
| 5. Histogram equalization | `output/equalized/` | `HistogramKernel` + `EqualizationLutKernel` + `ApplyLutKernel` (custom) |

## GPU techniques used
* **NPP with stream contexts.** The `_Ctx` NPP entry points are bound to the pipeline's own CUDA stream through an `NppStreamContext` that is built from the device properties (`src/npp_ops.cu`).
* **Pitched device memory.** Every buffer is allocated with `cudaMallocPitch` and copied with `cudaMemcpy2DAsync`. All kernels and NPP calls take a pitch, so rows are aligned for coalesced access.
* **Buffer reuse.** Device buffers are allocated once and grow only when a larger image arrives. The 103 images therefore cause only a few allocations instead of one per image and stage.
* **Shared-memory histogram.** Each block builds a private 256-bin histogram with fast shared-memory atomics, then merges it into the global histogram with at most 256 global atomics. The kernel uses a grid-stride loop and at most 1024 blocks.
* **Parallel prefix scan.** A single 256-thread block runs a Hillis–Steele inclusive scan of the histogram in shared memory. It finds `cdf_min` with `atomicMin` and writes the 256-entry equalization LUT.
* **Shared-memory LUT.** `ApplyLutKernel` stages the LUT in shared memory before it remaps pixels.
* **CUDA-event timing.** Upload, compute and download times are measured for every image with `cudaEvent`s.
* **Bit-exact verification.** The per-pixel math (`src/pixel_ops.h`) is written as `__host__ __device__` functions, so the CPU reference runs the *same* code. The Sobel magnitude uses an integer square root, so float rounding cannot cause the GPU and CPU to disagree.

## Dataset
`data/input/` holds 103 images from the [USC-SIPI Image Database](https://sipi.usc.edu/database/database.php), volumes *Textures* (64 images) and *Miscellaneous* (39 images). They were converted from TIFF to binary PGM (gray) / PPM (RGB) with `scripts/convert_to_pnm.py`, so the program needs no image library. The folder already contains the images. `scripts/fetch_data.sh` downloads and converts them again if needed. The images are used under the database's terms for research and educational use.

Any folder of 8-bit binary `.pgm`/`.ppm` files can be used instead: `--input my_folder`.

## Requirements
* CUDA toolkit with `nvcc` (10.x or newer) and the NPP libraries (`nppc`, `nppif`, `nppicc`), which come with the toolkit.
* An NVIDIA GPU.
* Optional: Python 3 + Pillow, only to convert the montages to PNG while packaging.

## Run on Google Colab (no local NVIDIA GPU needed)
Open [run_on_colab.ipynb](https://colab.research.google.com/github/harshit08042006/cuda-batch-image-pipeline/blob/main/run_on_colab.ipynb), select **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**. The notebook clones this repo, runs `./run.sh`, shows the summaries and before/after images, and downloads `proof_of_execution.tar.gz`.

## Build
```bash
make                 # NPP + custom kernels  ->  bin/batch_image_pipeline
make USE_NPP=0       # custom CUDA kernels only (if NPP is not installed)
make CXXSTD=c++14    # for CUDA 10.x
make ARCH=-arch=sm_75  # optional: target a specific GPU
make clean
```
If `nvcc` is not on `PATH`, the Makefile uses `/usr/local/cuda/bin/nvcc`.

## Run
The quickest way is the run script:
```bash
./run.sh                       # or: make run
./run.sh <input_dir> <output_dir> [extra flags]
```
`run.sh` builds the program if needed. If a build fails, it tries the next configuration in this order: NPP/C++17, NPP/C++14, no NPP. It then makes three runs over the whole dataset:

1. the full pipeline with NPP, every output saved and every image verified against the CPU (`output/logs/run_main_npp_verify.txt`);
2. the custom kernels only (`--no-npp`), verified (`output/logs/run_custom_kernels_verify.txt`);
3. a throughput benchmark of 5 passes over the batch (`output/logs/run_benchmark_repeat5.txt`).

Finally it runs `scripts/package_artifacts.sh`, which builds `proof_of_execution.tar.gz`.

### Command-line arguments
```
bin/batch_image_pipeline [options]
  --input DIR        input directory (default: data/input)
  --output DIR       output directory (default: output)
  --save LIST        comma-separated stages to write: gray, blur, edges,
                     binary, equalized, all or none (default: all)
  --threshold N      binary edge threshold, 0-255 (default: 64)
  --max-images N     process only the first N images (default: all)
  --repeat N         process the batch N times for benchmarking; files
                     are written on the first pass only (default: 1)
  --montages N       write before/after montages for N images spread
                     evenly over the batch (default: 8)
  --verify           compare every GPU stage with the CPU reference
                     and measure the CPU time
  --no-npp           use custom CUDA kernels instead of NPP for the
                     gray conversion and the Gaussian blur
  --device N         CUDA device index (default: 0)
  --quiet            print only the summary
  --help             show this message
```
Examples:
```bash
bin/batch_image_pipeline --verify
bin/batch_image_pipeline --save edges,binary --threshold 40 --max-images 20
bin/batch_image_pipeline --no-npp --repeat 10 --save none --quiet
```
The program exits with a non-zero status if an image fails to load or process, or if verification fails.

## Output
| Path | Content |
|---|---|
| `output/<stage>/<image>.pgm` | the result of each stage for every image (not committed, ~230 MB) |
| `output/before_after/<image>_before_after.{ppm,png}` | montage: original, gray, blur, edges, binary, equalized |
| `output/results.csv` | one row per image: size, upload/compute/download ms, CPU ms, PASS/FAIL, max difference per stage |
| `output/logs/` | build log, environment (GPU, driver, nvcc) and the console log of each run |
| `output/samples/` | every stage for 6 representative images (committed) |
| `output/output_manifest.txt` | a list of every output file produced |
| `proof_of_execution.tar.gz` | all of the above except the full per-stage folders |

The console shows one line per image and a summary at the end:
```
[pass 1]   45/103 1_5_01.pgm             1024x1024 c=1  up  ... ms  gpu ... ms  down ... ms  cpu ... ms  verify PASS (max diff g0 b0 e0 t0 q0)
...
========== Summary ==========
Images processed      : 103 (103 unique x 1 pass(es)), 0 failure(s)
Pixels processed      : 46.27 megapixels (largest image 1024x1024)
GPU compute total     : ... ms (6 stages, ... MPix/s)
CPU reference total   : ... ms for 103 images -> GPU compute speed-up ...x
Verification          : 103/103 images PASS
```

### How verification works
For each stage, the CPU reference takes the GPU's output of the previous stage as input, so an error in one stage does not spread to the next:
* custom-kernel stages (Sobel, threshold, equalization, and gray/blur with `--no-npp`) must match the CPU **exactly** (max difference 0);
* NPP gray conversion may differ by at most 2 levels (NPP uses floating-point coefficients);
* the NPP Gaussian uses NPP's own 5×5 coefficients, so its difference from the CPU's binomial filter is reported (`max_diff_blur`) but not judged.

## Project layout
```
src/main.cu            CLI parsing, batch loop, saving, montages, CSV, verification, summary
src/pipeline.{h,cu}    GpuPipeline: stream, events, pitched buffers, stage orchestration
src/kernels.{h,cu}     custom CUDA kernels (gray, Gaussian, Sobel, threshold, histogram, scan, LUT)
src/npp_ops.{h,cu}     NPP wrappers (stream context, RGB->gray, Gaussian); stubs when USE_NPP=0
src/pixel_ops.h        __host__ __device__ per-pixel math shared by the GPU and the CPU
src/cpu_reference.*    single-threaded CPU reference
src/image_io.*         dependency-free PGM/PPM I/O and directory helpers
scripts/               dataset download/conversion and artifact packaging
data/input/            the 103 input images
Makefile, run.sh       build and execution
```

## Code style
The code follows the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html): 2-space indentation, 80 columns, `CamelCase` functions and types, `snake_case` variables, `kConstant` constants, `trailing_underscore_` members, `SRC_FILE_H_` include guards, no exceptions and no `using namespace`. Errors are returned through `bool` + `std::string* error`. `cpplint` reports no errors:
```bash
pip install cpplint
cpplint --root=. --extensions=cu,cpp,h src/*
```

## Lessons learned
* **Hide library differences behind a small wrapper.** NPP's non-`_Ctx` functions are deprecated in recent toolkits. Using the `_Ctx` versions with a hand-built `NppStreamContext` (`src/npp_ops.cu`) works on every toolkit from 10.1 on. A compile-time switch (`USE_NPP`) lets the same code run where NPP is not installed.
* **Exact verification needs matching arithmetic.** A float `sqrtf` in the Sobel kernel could round differently on the GPU and the CPU, so the magnitude uses an integer square root instead. Fixed-point gray coefficients and integer rounding in the Gaussian and the equalization make the GPU and CPU results bit-identical.
* **Measure transfers separately from compute.** Each stage's kernels take very little time, so the PCIe copies can matter as much as the kernels, especially for small images. The CSV therefore records upload, compute and download time separately. Each stage reads the previous stage's result directly from GPU memory, and results are copied back only after all stages have run.
