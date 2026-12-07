// Copyright 2026 CUDA at Scale course project.
//
// Thin wrappers around the NVIDIA Performance Primitives (NPP) calls used by
// the pipeline. When the project is built with USE_NPP=0 (no NPP libraries
// available) NppAvailable() returns false and the pipeline uses the custom
// CUDA kernels instead.

#ifndef SRC_NPP_OPS_H_
#define SRC_NPP_OPS_H_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace imgproc {

// True when the binary was linked against NPP.
bool NppAvailable();

// Human-readable NPP library version, e.g. "12.2.1".
std::string NppVersionString();

// Binds subsequent NPP calls to |stream| on |device|.
bool NppSetStream(cudaStream_t stream, int device, std::string* error);

// RGB -> gray (nppiRGBToGray_8u_C3C1R_Ctx).
bool NppRgbToGray(const uint8_t* rgb, size_t rgb_pitch, uint8_t* gray,
                  size_t gray_pitch, int width, int height,
                  std::string* error);

// 5x5 Gaussian blur with replicated border
// (nppiFilterGaussBorder_8u_C1R_Ctx).
bool NppGaussian5x5(const uint8_t* src, size_t src_pitch, uint8_t* dst,
                    size_t dst_pitch, int width, int height,
                    std::string* error);

}  // namespace imgproc

#endif  // SRC_NPP_OPS_H_
