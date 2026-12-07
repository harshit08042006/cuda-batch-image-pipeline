// Copyright 2026 CUDA at Scale course project.
//
// Per-pixel math shared by the CUDA kernels and the CPU reference.
// Every function is __host__ __device__ when compiled by nvcc, so the GPU
// and the CPU compute bit-identical results and the batch can be verified
// exactly.

#ifndef SRC_PIXEL_OPS_H_
#define SRC_PIXEL_OPS_H_

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define IMGPROC_HD __host__ __device__ __forceinline__
#else
#define IMGPROC_HD inline
#endif

namespace imgproc {

constexpr int kHistogramBins = 256;

IMGPROC_HD int ClampInt(int value, int low, int high) {
  return value < low ? low : (value > high ? high : value);
}

// ITU-R BT.601 luma in 8.8 fixed point: 77 + 150 + 29 = 256.
IMGPROC_HD uint8_t RgbToGrayPixel(uint8_t r, uint8_t g, uint8_t b) {
  return static_cast<uint8_t>((77 * r + 150 * g + 29 * b + 128) >> 8);
}

// 5x5 binomial (Gaussian) filter, kernel [1 4 6 4 1]^T [1 4 6 4 1] / 256,
// replicated border.
IMGPROC_HD uint8_t Gaussian5x5At(const uint8_t* src, size_t pitch, int width,
                                 int height, int x, int y) {
  const int kTaps[5] = {1, 4, 6, 4, 1};
  int sum = 0;
  for (int dy = -2; dy <= 2; ++dy) {
    const uint8_t* row = src + ClampInt(y + dy, 0, height - 1) * pitch;
    int row_sum = 0;
    for (int dx = -2; dx <= 2; ++dx) {
      row_sum += kTaps[dx + 2] * row[ClampInt(x + dx, 0, width - 1)];
    }
    sum += kTaps[dy + 2] * row_sum;
  }
  return static_cast<uint8_t>((sum + 128) >> 8);
}

// round(sqrt(value)) clamped to 255, using integer math only so that host
// and device always agree.
IMGPROC_HD uint8_t RoundedSqrtClamped(int value) {
  // round(sqrt(v)) >= 256  <=>  v >= 255.5^2 = 65280.25.
  if (value >= 65281) return 255;
  int root = 0;
  int bit = 1 << 16;  // Largest power of four that fits the range.
  int rest = value;
  while (bit > rest) bit >>= 2;
  while (bit != 0) {
    if (rest >= root + bit) {
      rest -= root + bit;
      root = (root >> 1) + bit;
    } else {
      root >>= 1;
    }
    bit >>= 2;
  }
  // root = floor(sqrt(value)), rest = value - root^2.
  // sqrt(value) >= root + 0.5  <=>  rest > root.
  if (rest > root) ++root;
  return static_cast<uint8_t>(root);
}

// Sobel gradient magnitude, replicated border.
IMGPROC_HD uint8_t SobelMagnitudeAt(const uint8_t* src, size_t pitch,
                                    int width, int height, int x, int y) {
  const int xm = ClampInt(x - 1, 0, width - 1);
  const int xp = ClampInt(x + 1, 0, width - 1);
  const uint8_t* row_m = src + ClampInt(y - 1, 0, height - 1) * pitch;
  const uint8_t* row_0 = src + y * pitch;
  const uint8_t* row_p = src + ClampInt(y + 1, 0, height - 1) * pitch;
  const int gx = (row_m[xp] + 2 * row_0[xp] + row_p[xp]) -
                 (row_m[xm] + 2 * row_0[xm] + row_p[xm]);
  const int gy = (row_p[xm] + 2 * row_p[x] + row_p[xp]) -
                 (row_m[xm] + 2 * row_m[x] + row_m[xp]);
  return RoundedSqrtClamped(gx * gx + gy * gy);
}

IMGPROC_HD uint8_t ThresholdPixel(uint8_t value, int threshold) {
  return value >= threshold ? 255 : 0;
}

// Histogram-equalization mapping for one gray level:
//   round((cdf - cdf_min) * 255 / (total - cdf_min)).
// cdf_min is the smallest non-zero value of the cumulative histogram.
IMGPROC_HD uint8_t EqualizeLevel(int level, unsigned int cdf,
                                 unsigned int cdf_min, unsigned int total) {
  if (total <= cdf_min) return static_cast<uint8_t>(level);  // Flat image.
  if (cdf <= cdf_min) return 0;
  const uint64_t numerator = static_cast<uint64_t>(cdf - cdf_min) * 255u;
  const unsigned int denominator = total - cdf_min;
  return static_cast<uint8_t>((numerator + denominator / 2) / denominator);
}

}  // namespace imgproc

#endif  // SRC_PIXEL_OPS_H_
