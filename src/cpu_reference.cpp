// Copyright 2026 CUDA at Scale course project.

#include "src/cpu_reference.h"

#include <algorithm>
#include <cstdlib>
#include <vector>

#include "src/pixel_ops.h"

namespace imgproc {

void CpuRgbToGray(const uint8_t* rgb, int width, int height,
                  std::vector<uint8_t>* gray) {
  const size_t count = static_cast<size_t>(width) * height;
  gray->resize(count);
  for (size_t i = 0; i < count; ++i) {
    (*gray)[i] = RgbToGrayPixel(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]);
  }
}

void CpuGaussian5x5(const uint8_t* src, int width, int height,
                    std::vector<uint8_t>* dst) {
  dst->resize(static_cast<size_t>(width) * height);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      (*dst)[static_cast<size_t>(y) * width + x] =
          Gaussian5x5At(src, width, width, height, x, y);
    }
  }
}

void CpuSobelMagnitude(const uint8_t* src, int width, int height,
                       std::vector<uint8_t>* dst) {
  dst->resize(static_cast<size_t>(width) * height);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      (*dst)[static_cast<size_t>(y) * width + x] =
          SobelMagnitudeAt(src, width, width, height, x, y);
    }
  }
}

void CpuThreshold(const uint8_t* src, int width, int height, int threshold,
                  std::vector<uint8_t>* dst) {
  const size_t count = static_cast<size_t>(width) * height;
  dst->resize(count);
  for (size_t i = 0; i < count; ++i) {
    (*dst)[i] = ThresholdPixel(src[i], threshold);
  }
}

void CpuEqualizeHistogram(const uint8_t* src, int width, int height,
                          std::vector<uint8_t>* dst) {
  const size_t count = static_cast<size_t>(width) * height;
  unsigned int histogram[kHistogramBins] = {0};
  for (size_t i = 0; i < count; ++i) ++histogram[src[i]];

  unsigned int cdf[kHistogramBins];
  unsigned int running = 0;
  unsigned int cdf_min = 0;
  for (int level = 0; level < kHistogramBins; ++level) {
    running += histogram[level];
    cdf[level] = running;
    if (cdf_min == 0 && running > 0) cdf_min = running;
  }
  uint8_t lut[kHistogramBins];
  for (int level = 0; level < kHistogramBins; ++level) {
    lut[level] = EqualizeLevel(level, cdf[level], cdf_min,
                               static_cast<unsigned int>(count));
  }
  dst->resize(count);
  for (size_t i = 0; i < count; ++i) (*dst)[i] = lut[src[i]];
}

int MaxAbsDifference(const std::vector<uint8_t>& a,
                     const std::vector<uint8_t>& b) {
  if (a.size() != b.size()) return 256;
  int worst = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    worst = std::max(worst, std::abs(static_cast<int>(a[i]) - b[i]));
  }
  return worst;
}

}  // namespace imgproc
