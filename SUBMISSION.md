# Submission form content

## Project Title
GPU Batch Image Pipeline: NPP and Custom CUDA Kernels for Edge Detection and Histogram Equalization on 103 USC-SIPI Images

## Code repository URL
`https://github.com/<your-username>/cuda-batch-image-pipeline`

## Proof of execution artifacts
Upload `proof_of_execution.tar.gz`. `./run.sh` creates it in the project root. It contains:
* `output/logs/`: the environment (GPU, driver, nvcc), the build log and the console log of three runs: NPP pipeline with verification, custom kernels only with verification, and a 5-pass benchmark;
* `output/results.csv`: per-image timings and verification results for all 103 images;
* `output/before_after/*.png`: before/after montages (original, gray, blur, edges, binary, equalized);
* `output/samples/`: every pipeline stage for 6 representative images, with the input image for each;
* `output/output_manifest.txt`: a list of all 515 stage images produced (103 images × 5 stages).

## Code Project Description (paste into the form)

For this project I built a batch image-processing pipeline in CUDA C++ that runs on the GPU over a whole folder of images. The dataset is 103 images from the USC-SIPI database (the Textures and Miscellaneous volumes): 46 megapixels in total, mixing 256×256, 512×512 and 1024×1024 images, gray and RGB. I converted the images to PGM/PPM so that the program has no image-library dependency.

For every image the program runs five stages on the GPU. First, RGB inputs are converted to gray with NPP (nppiRGBToGray_8u_C3C1R_Ctx). Second, the gray image is smoothed with a 5×5 Gaussian, also from NPP (nppiFilterGaussBorder_8u_C1R_Ctx). Third, a custom kernel computes the Sobel gradient magnitude. Fourth, another custom kernel thresholds it into a binary edge map. Fifth, the gray image is histogram-equalized with three custom kernels. The first builds the histogram with per-block shared-memory atomics. The second, a single block, runs a Hillis–Steele prefix scan in shared memory, finds cdf_min with atomicMin and writes the 256-entry LUT. The third applies the LUT from shared memory. All buffers use pitched device memory. They are allocated once and grown only when a larger image arrives. NPP is bound to the pipeline's own stream through an NppStreamContext. CUDA events time the upload, compute and download of every image.

The program is controlled from the command line. Arguments set the input and output folders, which stages to save, the edge threshold, the number of images, the number of repeated benchmark passes and the number of montages. Two more flags turn on CPU verification (--verify) and replace the NPP calls with my own kernels (--no-npp). run.sh builds the project and runs it three ways: with NPP and verification, with custom kernels only and verification, and as a 5-pass benchmark. It then packages the logs, a per-image CSV, before/after montages and sample outputs.

The main lesson was about verification. To check the GPU results I wrote a single-threaded CPU reference. I put the per-pixel math in __host__ __device__ functions so that the CPU and the GPU run exactly the same code. A float sqrtf in the Sobel kernel could round differently on the two sides, so the magnitude uses an integer square root. As a result, the custom-kernel stages can be required to match the CPU bit for bit. NPP's Gaussian uses its own coefficients, so for that stage the program reports the difference instead of failing. I also learned that NPP's older non-_Ctx functions are deprecated, so I wrapped the _Ctx versions in a small module. A build switch (USE_NPP=0) lets the same code run with only my own kernels where NPP is missing. Finally, the kernels themselves are very fast, so transfers can make up a large part of the per-image time. That is why upload, compute and download are timed separately, every stage reads the previous stage's result directly from GPU memory, and results are copied back only at the end.

Results (from output/logs/run_main_npp_verify.txt): <paste the "Summary" block here: images processed, GPU compute time and MPix/s, CPU time and speed-up, and "Verification: 103/103 images PASS">.
