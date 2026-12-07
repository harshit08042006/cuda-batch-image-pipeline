// Copyright 2026 CUDA at Scale course project.

#include "src/npp_ops.h"

#include <string>

#ifdef IMGPROC_USE_NPP
#include <npp.h>
#endif

namespace imgproc {

#ifdef IMGPROC_USE_NPP

namespace {

NppStreamContext g_npp_context = {};

bool CheckNpp(NppStatus status, const char* what, std::string* error) {
  if (status >= NPP_SUCCESS) return true;  // Positive values are warnings.
  *error = std::string(what) + " failed with NppStatus " +
           std::to_string(static_cast<int>(status));
  return false;
}

}  // namespace

bool NppAvailable() { return true; }

std::string NppVersionString() {
  const NppLibraryVersion* version = nppGetLibVersion();
  if (version == nullptr) return "unknown";
  return std::to_string(version->major) + "." +
         std::to_string(version->minor) + "." +
         std::to_string(version->build);
}

bool NppSetStream(cudaStream_t stream, int device, std::string* error) {
  cudaDeviceProp properties;
  const cudaError_t status = cudaGetDeviceProperties(&properties, device);
  if (status != cudaSuccess) {
    *error = std::string("cudaGetDeviceProperties: ") +
             cudaGetErrorString(status);
    return false;
  }
  g_npp_context = NppStreamContext();
  g_npp_context.hStream = stream;
  g_npp_context.nCudaDeviceId = device;
  g_npp_context.nMultiProcessorCount = properties.multiProcessorCount;
  g_npp_context.nMaxThreadsPerMultiProcessor =
      properties.maxThreadsPerMultiProcessor;
  g_npp_context.nMaxThreadsPerBlock = properties.maxThreadsPerBlock;
  g_npp_context.nSharedMemPerBlock = properties.sharedMemPerBlock;
  g_npp_context.nCudaDevAttrComputeCapabilityMajor = properties.major;
  g_npp_context.nCudaDevAttrComputeCapabilityMinor = properties.minor;
  // nStreamFlags stays 0 (cudaStreamDefault): the pipeline stream is
  // created with default flags.
  return true;
}

bool NppRgbToGray(const uint8_t* rgb, size_t rgb_pitch, uint8_t* gray,
                  size_t gray_pitch, int width, int height,
                  std::string* error) {
  const NppiSize roi = {width, height};
  return CheckNpp(nppiRGBToGray_8u_C3C1R_Ctx(
                      rgb, static_cast<int>(rgb_pitch), gray,
                      static_cast<int>(gray_pitch), roi, g_npp_context),
                  "nppiRGBToGray_8u_C3C1R_Ctx", error);
}

bool NppGaussian5x5(const uint8_t* src, size_t src_pitch, uint8_t* dst,
                    size_t dst_pitch, int width, int height,
                    std::string* error) {
  const NppiSize size = {width, height};
  const NppiPoint offset = {0, 0};
  return CheckNpp(nppiFilterGaussBorder_8u_C1R_Ctx(
                      src, static_cast<Npp32s>(src_pitch), size, offset, dst,
                      static_cast<Npp32s>(dst_pitch), size,
                      NPP_MASK_SIZE_5_X_5, NPP_BORDER_REPLICATE,
                      g_npp_context),
                  "nppiFilterGaussBorder_8u_C1R_Ctx", error);
}

#else  // !IMGPROC_USE_NPP

bool NppAvailable() { return false; }

std::string NppVersionString() { return "not linked"; }

bool NppSetStream(cudaStream_t, int, std::string*) { return true; }

bool NppRgbToGray(const uint8_t*, size_t, uint8_t*, size_t, int, int,
                  std::string* error) {
  *error = "built without NPP (USE_NPP=0)";
  return false;
}

bool NppGaussian5x5(const uint8_t*, size_t, uint8_t*, size_t, int, int,
                    std::string* error) {
  *error = "built without NPP (USE_NPP=0)";
  return false;
}

#endif  // IMGPROC_USE_NPP

}  // namespace imgproc
