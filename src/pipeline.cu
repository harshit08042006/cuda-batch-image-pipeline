// Copyright 2026 CUDA at Scale course project.

#include "src/pipeline.h"

#include <string>
#include <vector>

#include "src/kernels.h"
#include "src/npp_ops.h"
#include "src/pixel_ops.h"

namespace imgproc {
namespace {

bool Check(cudaError_t status, const char* what, std::string* error) {
  if (status == cudaSuccess) return true;
  *error = std::string(what) + ": " + cudaGetErrorString(status);
  return false;
}

}  // namespace

GpuPipeline::~GpuPipeline() {
  FreeBuffers();
  if (start_ != nullptr) cudaEventDestroy(start_);
  if (uploaded_ != nullptr) cudaEventDestroy(uploaded_);
  if (computed_ != nullptr) cudaEventDestroy(computed_);
  if (downloaded_ != nullptr) cudaEventDestroy(downloaded_);
  if (stream_ != nullptr) cudaStreamDestroy(stream_);
}

bool GpuPipeline::Init(int device, bool use_npp, std::string* error) {
  device_ = device;
  use_npp_ = use_npp;
  if (!Check(cudaSetDevice(device), "cudaSetDevice", error) ||
      !Check(cudaStreamCreate(&stream_), "cudaStreamCreate", error) ||
      !Check(cudaEventCreate(&start_), "cudaEventCreate", error) ||
      !Check(cudaEventCreate(&uploaded_), "cudaEventCreate", error) ||
      !Check(cudaEventCreate(&computed_), "cudaEventCreate", error) ||
      !Check(cudaEventCreate(&downloaded_), "cudaEventCreate", error) ||
      !Check(cudaMalloc(&histogram_, kHistogramBins * sizeof(unsigned int)),
             "cudaMalloc(histogram)", error) ||
      !Check(cudaMalloc(&lut_, kHistogramBins), "cudaMalloc(lut)", error)) {
    return false;
  }
  if (use_npp_ && !NppSetStream(stream_, device_, error)) return false;
  initialized_ = true;
  return true;
}

void GpuPipeline::FreeBuffers() {
  DeviceImage* images[] = {&rgb_, &gray_, &blur_, &edges_, &binary_,
                           &equalized_};
  for (DeviceImage* image : images) {
    if (image->data != nullptr) cudaFree(image->data);
    *image = DeviceImage();
  }
  capacity_width_ = 0;
  capacity_height_ = 0;
}

bool GpuPipeline::EnsureCapacity(int width, int height, std::string* error) {
  if (width <= capacity_width_ && height <= capacity_height_) return true;
  const int new_width = width > capacity_width_ ? width : capacity_width_;
  const int new_height = height > capacity_height_ ? height : capacity_height_;
  FreeBuffers();
  void* data = nullptr;
  if (!Check(cudaMallocPitch(&data, &rgb_.pitch, 3 * new_width, new_height),
             "cudaMallocPitch(rgb)", error)) {
    return false;
  }
  rgb_.data = static_cast<uint8_t*>(data);
  DeviceImage* gray_images[] = {&gray_, &blur_, &edges_, &binary_,
                                &equalized_};
  for (DeviceImage* image : gray_images) {
    if (!Check(cudaMallocPitch(&data, &image->pitch, new_width, new_height),
               "cudaMallocPitch", error)) {
      return false;
    }
    image->data = static_cast<uint8_t*>(data);
  }
  capacity_width_ = new_width;
  capacity_height_ = new_height;
  return true;
}

bool GpuPipeline::Download(const DeviceImage& image, int width, int height,
                           std::vector<uint8_t>* host) {
  host->resize(static_cast<size_t>(width) * height);
  return cudaMemcpy2DAsync(host->data(), width, image.data, image.pitch,
                           width, height, cudaMemcpyDeviceToHost,
                           stream_) == cudaSuccess;
}

bool GpuPipeline::Process(const Image& input, int threshold,
                          StageOutputs* outputs, StageTimings* timings,
                          std::string* error) {
  if (!initialized_) {
    *error = "pipeline not initialized";
    return false;
  }
  if (input.channels != 1 && input.channels != 3) {
    *error = "unsupported channel count";
    return false;
  }
  const int width = input.width;
  const int height = input.height;
  if (!EnsureCapacity(width, height, error)) return false;

  // 1. Upload. Gray input goes straight into the gray buffer.
  cudaEventRecord(start_, stream_);
  const DeviceImage& upload_target = input.channels == 3 ? rgb_ : gray_;
  if (!Check(cudaMemcpy2DAsync(upload_target.data, upload_target.pitch,
                               input.pixels.data(), input.RowBytes(),
                               input.RowBytes(), height,
                               cudaMemcpyHostToDevice, stream_),
             "upload", error)) {
    return false;
  }
  cudaEventRecord(uploaded_, stream_);

  // 2. Compute.
  if (input.channels == 3) {
    if (use_npp_) {
      if (!NppRgbToGray(rgb_.data, rgb_.pitch, gray_.data, gray_.pitch, width,
                        height, error)) {
        return false;
      }
    } else {
      LaunchRgbToGray(rgb_.data, rgb_.pitch, gray_.data, gray_.pitch, width,
                      height, stream_);
    }
  }
  if (use_npp_) {
    if (!NppGaussian5x5(gray_.data, gray_.pitch, blur_.data, blur_.pitch,
                        width, height, error)) {
      return false;
    }
  } else {
    LaunchGaussian5x5(gray_.data, gray_.pitch, blur_.data, blur_.pitch, width,
                      height, stream_);
  }
  LaunchSobelMagnitude(blur_.data, blur_.pitch, edges_.data, edges_.pitch,
                       width, height, stream_);
  LaunchThreshold(edges_.data, edges_.pitch, binary_.data, binary_.pitch,
                  width, height, threshold, stream_);
  LaunchEqualizeHistogram(gray_.data, gray_.pitch, equalized_.data,
                          equalized_.pitch, width, height, histogram_, lut_,
                          stream_);
  if (!Check(cudaGetLastError(), "kernel launch", error)) return false;
  cudaEventRecord(computed_, stream_);

  // 3. Download every stage.
  const bool downloaded = Download(gray_, width, height, &outputs->gray) &&
                          Download(blur_, width, height, &outputs->blur) &&
                          Download(edges_, width, height, &outputs->edges) &&
                          Download(binary_, width, height, &outputs->binary) &&
                          Download(equalized_, width, height,
                                   &outputs->equalized);
  if (!downloaded) {
    *error = std::string("download: ") +
             cudaGetErrorString(cudaGetLastError());
    return false;
  }
  cudaEventRecord(downloaded_, stream_);
  if (!Check(cudaEventSynchronize(downloaded_), "cudaEventSynchronize",
             error)) {
    return false;
  }
  cudaEventElapsedTime(&timings->upload_ms, start_, uploaded_);
  cudaEventElapsedTime(&timings->compute_ms, uploaded_, computed_);
  cudaEventElapsedTime(&timings->download_ms, computed_, downloaded_);
  return true;
}

}  // namespace imgproc
