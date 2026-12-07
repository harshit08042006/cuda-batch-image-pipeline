// Copyright 2026 CUDA at Scale course project.
//
// Single-threaded CPU implementation of every pipeline stage. It is used to
// verify the GPU output and to measure the GPU speed-up. All images are
// tightly packed (pitch == width * channels).

#ifndef SRC_CPU_REFERENCE_H_
#define SRC_CPU_REFERENCE_H_

#include <cstdint>
#include <vector>

namespace imgproc {

void CpuRgbToGray(const uint8_t* rgb, int width, int height,
                  std::vector<uint8_t>* gray);
void CpuGaussian5x5(const uint8_t* src, int width, int height,
                    std::vector<uint8_t>* dst);
void CpuSobelMagnitude(const uint8_t* src, int width, int height,
                       std::vector<uint8_t>* dst);
void CpuThreshold(const uint8_t* src, int width, int height, int threshold,
                  std::vector<uint8_t>* dst);
void CpuEqualizeHistogram(const uint8_t* src, int width, int height,
                          std::vector<uint8_t>* dst);

// Largest absolute per-pixel difference between two equally sized buffers.
int MaxAbsDifference(const std::vector<uint8_t>& a,
                     const std::vector<uint8_t>& b);

}  // namespace imgproc

#endif  // SRC_CPU_REFERENCE_H_
