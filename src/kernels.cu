// Copyright 2026 CUDA at Scale course project.

#include "src/kernels.h"

#include "src/pixel_ops.h"

namespace imgproc {
namespace {

constexpr int kBlockWidth = 32;
constexpr int kBlockHeight = 8;
constexpr int kThreadsPerBlock1d = 256;
constexpr int kMaxHistogramBlocks = 1024;

static_assert(kBlockWidth * kBlockHeight == kHistogramBins,
              "ApplyLutKernel loads the LUT with one thread per bin");
static_assert(kThreadsPerBlock1d == kHistogramBins,
              "EqualizationLutKernel uses one thread per bin");

dim3 Grid2d(int width, int height) {
  return dim3((width + kBlockWidth - 1) / kBlockWidth,
              (height + kBlockHeight - 1) / kBlockHeight);
}

__global__ void RgbToGrayKernel(const uint8_t* rgb, size_t rgb_pitch,
                                uint8_t* gray, size_t gray_pitch, int width,
                                int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const uint8_t* pixel = rgb + y * rgb_pitch + 3 * x;
  gray[y * gray_pitch + x] = RgbToGrayPixel(pixel[0], pixel[1], pixel[2]);
}

__global__ void Gaussian5x5Kernel(const uint8_t* src, size_t src_pitch,
                                  uint8_t* dst, size_t dst_pitch, int width,
                                  int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  dst[y * dst_pitch + x] = Gaussian5x5At(src, src_pitch, width, height, x, y);
}

__global__ void SobelMagnitudeKernel(const uint8_t* src, size_t src_pitch,
                                     uint8_t* dst, size_t dst_pitch,
                                     int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  dst[y * dst_pitch + x] =
      SobelMagnitudeAt(src, src_pitch, width, height, x, y);
}

__global__ void ThresholdKernel(const uint8_t* src, size_t src_pitch,
                                uint8_t* dst, size_t dst_pitch, int width,
                                int height, int threshold) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  dst[y * dst_pitch + x] = ThresholdPixel(src[y * src_pitch + x], threshold);
}

// Each block accumulates a private histogram in shared memory (cheap
// shared-memory atomics), then merges it into the global histogram.
__global__ void HistogramKernel(const uint8_t* src, size_t src_pitch,
                                int width, int height,
                                unsigned int* histogram) {
  __shared__ unsigned int local_bins[kHistogramBins];
  for (int i = threadIdx.x; i < kHistogramBins; i += blockDim.x) {
    local_bins[i] = 0;
  }
  __syncthreads();

  const int64_t total = static_cast<int64_t>(width) * height;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
       i < total; i += stride) {
    const int y = static_cast<int>(i / width);
    const int x = static_cast<int>(i - static_cast<int64_t>(y) * width);
    atomicAdd(&local_bins[src[y * src_pitch + x]], 1u);
  }
  __syncthreads();

  for (int i = threadIdx.x; i < kHistogramBins; i += blockDim.x) {
    if (local_bins[i] != 0) atomicAdd(&histogram[i], local_bins[i]);
  }
}

// One block of kHistogramBins threads: Hillis-Steele inclusive scan of the
// histogram in shared memory, then one LUT entry per thread.
__global__ void EqualizationLutKernel(const unsigned int* histogram,
                                      unsigned int total, uint8_t* lut) {
  __shared__ unsigned int cdf[kHistogramBins];
  __shared__ unsigned int cdf_min;
  const int level = threadIdx.x;
  cdf[level] = histogram[level];
  if (level == 0) cdf_min = 0xFFFFFFFFu;
  __syncthreads();

  for (int offset = 1; offset < kHistogramBins; offset <<= 1) {
    const unsigned int addend = level >= offset ? cdf[level - offset] : 0u;
    __syncthreads();
    cdf[level] += addend;
    __syncthreads();
  }
  if (cdf[level] > 0) atomicMin(&cdf_min, cdf[level]);
  __syncthreads();

  lut[level] = EqualizeLevel(level, cdf[level], cdf_min, total);
}

__global__ void ApplyLutKernel(const uint8_t* src, size_t src_pitch,
                               uint8_t* dst, size_t dst_pitch, int width,
                               int height, const uint8_t* lut) {
  __shared__ uint8_t shared_lut[kHistogramBins];
  shared_lut[threadIdx.y * blockDim.x + threadIdx.x] =
      lut[threadIdx.y * blockDim.x + threadIdx.x];
  __syncthreads();

  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  dst[y * dst_pitch + x] = shared_lut[src[y * src_pitch + x]];
}

}  // namespace

void LaunchRgbToGray(const uint8_t* rgb, size_t rgb_pitch, uint8_t* gray,
                     size_t gray_pitch, int width, int height,
                     cudaStream_t stream) {
  const dim3 block(kBlockWidth, kBlockHeight);
  RgbToGrayKernel<<<Grid2d(width, height), block, 0, stream>>>(
      rgb, rgb_pitch, gray, gray_pitch, width, height);
}

void LaunchGaussian5x5(const uint8_t* src, size_t src_pitch, uint8_t* dst,
                       size_t dst_pitch, int width, int height,
                       cudaStream_t stream) {
  const dim3 block(kBlockWidth, kBlockHeight);
  Gaussian5x5Kernel<<<Grid2d(width, height), block, 0, stream>>>(
      src, src_pitch, dst, dst_pitch, width, height);
}

void LaunchSobelMagnitude(const uint8_t* src, size_t src_pitch, uint8_t* dst,
                          size_t dst_pitch, int width, int height,
                          cudaStream_t stream) {
  const dim3 block(kBlockWidth, kBlockHeight);
  SobelMagnitudeKernel<<<Grid2d(width, height), block, 0, stream>>>(
      src, src_pitch, dst, dst_pitch, width, height);
}

void LaunchThreshold(const uint8_t* src, size_t src_pitch, uint8_t* dst,
                     size_t dst_pitch, int width, int height, int threshold,
                     cudaStream_t stream) {
  const dim3 block(kBlockWidth, kBlockHeight);
  ThresholdKernel<<<Grid2d(width, height), block, 0, stream>>>(
      src, src_pitch, dst, dst_pitch, width, height, threshold);
}

void LaunchEqualizeHistogram(const uint8_t* src, size_t src_pitch,
                             uint8_t* dst, size_t dst_pitch, int width,
                             int height, unsigned int* histogram,
                             uint8_t* lut, cudaStream_t stream) {
  cudaMemsetAsync(histogram, 0, kHistogramBins * sizeof(unsigned int),
                  stream);
  const int64_t total = static_cast<int64_t>(width) * height;
  int64_t blocks = (total + kThreadsPerBlock1d - 1) / kThreadsPerBlock1d;
  if (blocks > kMaxHistogramBlocks) blocks = kMaxHistogramBlocks;
  HistogramKernel<<<static_cast<int>(blocks), kThreadsPerBlock1d, 0,
                    stream>>>(src, src_pitch, width, height, histogram);
  EqualizationLutKernel<<<1, kHistogramBins, 0, stream>>>(
      histogram, static_cast<unsigned int>(total), lut);
  const dim3 block(kBlockWidth, kBlockHeight);
  ApplyLutKernel<<<Grid2d(width, height), block, 0, stream>>>(
      src, src_pitch, dst, dst_pitch, width, height, lut);
}

}  // namespace imgproc
