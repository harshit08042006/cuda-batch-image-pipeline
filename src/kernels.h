// Copyright 2026 CUDA at Scale course project.
//
// Hand-written CUDA kernels. Every Launch* function enqueues work on
// |stream| and returns immediately; errors are reported through
// cudaGetLastError() by the caller. All device images are pitched
// (cudaMallocPitch), pitches are in bytes.

#ifndef SRC_KERNELS_H_
#define SRC_KERNELS_H_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace imgproc {

void LaunchRgbToGray(const uint8_t* rgb, size_t rgb_pitch, uint8_t* gray,
                     size_t gray_pitch, int width, int height,
                     cudaStream_t stream);

void LaunchGaussian5x5(const uint8_t* src, size_t src_pitch, uint8_t* dst,
                       size_t dst_pitch, int width, int height,
                       cudaStream_t stream);

void LaunchSobelMagnitude(const uint8_t* src, size_t src_pitch, uint8_t* dst,
                          size_t dst_pitch, int width, int height,
                          cudaStream_t stream);

void LaunchThreshold(const uint8_t* src, size_t src_pitch, uint8_t* dst,
                     size_t dst_pitch, int width, int height, int threshold,
                     cudaStream_t stream);

// Histogram equalization in three kernels: a shared-memory histogram, a
// single-block prefix scan that builds the look-up table, and the LUT
// application. |histogram| must hold kHistogramBins unsigned ints and |lut|
// kHistogramBins bytes of device memory.
void LaunchEqualizeHistogram(const uint8_t* src, size_t src_pitch,
                             uint8_t* dst, size_t dst_pitch, int width,
                             int height, unsigned int* histogram,
                             uint8_t* lut, cudaStream_t stream);

}  // namespace imgproc

#endif  // SRC_KERNELS_H_
