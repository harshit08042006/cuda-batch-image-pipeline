// Copyright 2026 CUDA at Scale course project.
//
// GpuPipeline runs the full per-image processing chain on the GPU:
//
//   input --(RGB only)--> gray --> Gaussian 5x5 --> Sobel magnitude
//                          |                          |
//                          |                          +--> binary edges
//                          +--> histogram equalization
//
// Device buffers are allocated once and grown only when a larger image
// arrives, so a batch of hundreds of images causes very few allocations.

#ifndef SRC_PIPELINE_H_
#define SRC_PIPELINE_H_

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "src/image_io.h"

namespace imgproc {

// Host copies of every stage, tightly packed, one byte per pixel.
struct StageOutputs {
  std::vector<uint8_t> gray;
  std::vector<uint8_t> blur;
  std::vector<uint8_t> edges;
  std::vector<uint8_t> binary;
  std::vector<uint8_t> equalized;
};

// GPU times measured with CUDA events, in milliseconds.
struct StageTimings {
  float upload_ms = 0.0f;
  float compute_ms = 0.0f;
  float download_ms = 0.0f;
};

class GpuPipeline {
 public:
  GpuPipeline() = default;
  ~GpuPipeline();
  GpuPipeline(const GpuPipeline&) = delete;
  GpuPipeline& operator=(const GpuPipeline&) = delete;

  // Selects |device|, creates the stream and events. With |use_npp| the
  // gray conversion and the Gaussian blur are NPP calls; otherwise every
  // stage uses the custom kernels.
  bool Init(int device, bool use_npp, std::string* error);

  // Processes one image and copies every stage back into |outputs|.
  bool Process(const Image& input, int threshold, StageOutputs* outputs,
               StageTimings* timings, std::string* error);

  bool use_npp() const { return use_npp_; }

 private:
  struct DeviceImage {
    uint8_t* data = nullptr;
    size_t pitch = 0;
  };

  bool EnsureCapacity(int width, int height, std::string* error);
  void FreeBuffers();
  bool Download(const DeviceImage& image, int width, int height,
                std::vector<uint8_t>* host);

  int device_ = 0;
  bool use_npp_ = false;
  bool initialized_ = false;
  cudaStream_t stream_ = nullptr;
  cudaEvent_t start_ = nullptr;
  cudaEvent_t uploaded_ = nullptr;
  cudaEvent_t computed_ = nullptr;
  cudaEvent_t downloaded_ = nullptr;

  int capacity_width_ = 0;
  int capacity_height_ = 0;
  DeviceImage rgb_;  // 3 bytes per pixel, only used for PPM input.
  DeviceImage gray_;
  DeviceImage blur_;
  DeviceImage edges_;
  DeviceImage binary_;
  DeviceImage equalized_;
  unsigned int* histogram_ = nullptr;
  uint8_t* lut_ = nullptr;
};

}  // namespace imgproc

#endif  // SRC_PIPELINE_H_
