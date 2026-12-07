// Copyright 2026 CUDA at Scale course project.
//
// batch_image_pipeline: runs a GPU image-processing pipeline (NPP + custom
// CUDA kernels) over every PGM/PPM image in a directory, saves the results,
// optionally verifies them against a CPU reference, and writes a CSV report
// plus before/after montages.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "src/cpu_reference.h"
#include "src/image_io.h"
#include "src/npp_ops.h"
#include "src/pipeline.h"

namespace imgproc {
namespace {

constexpr int kMontagePanelSize = 320;
constexpr int kMontageGap = 4;

struct Options {
  std::string input_dir = "data/input";
  std::string output_dir = "output";
  std::vector<std::string> save_stages = {"gray", "blur", "edges", "binary",
                                          "equalized"};
  int threshold = 64;
  int max_images = 0;  // 0 = all images.
  int repeat = 1;
  int montage_count = 8;
  int device = 0;
  bool use_npp = true;
  bool verify = false;
  bool quiet = false;
};

const char kUsage[] = R"(Usage: batch_image_pipeline [options]

Runs gray conversion, 5x5 Gaussian blur, Sobel edge magnitude, edge
thresholding and histogram equalization on the GPU for every .pgm/.ppm
image in the input directory.

Options:
  --input DIR        input directory (default: data/input)
  --output DIR       output directory (default: output)
  --save LIST        comma-separated stages to write: gray, blur, edges,
                     binary, equalized, all or none (default: all)
  --threshold N      binary edge threshold, 0-255 (default: 64)
  --max-images N     process only the first N images (default: all)
  --repeat N         process the batch N times for benchmarking; files
                     are written on the first pass only (default: 1)
  --montages N       write before/after montages for N images spread
                     evenly over the batch (default: 8)
  --verify           compare every GPU stage with the CPU reference
                     and measure the CPU time
  --no-npp           use custom CUDA kernels instead of NPP for the
                     gray conversion and the Gaussian blur
  --device N         CUDA device index (default: 0)
  --quiet            print only the summary
  --help             show this message
)";

std::vector<std::string> SplitCommaList(const std::string& text) {
  std::vector<std::string> items;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) {
    if (!item.empty()) items.push_back(item);
  }
  return items;
}

bool ParseInt(const std::string& text, int low, int high, int* value) {
  char* end = nullptr;
  const long parsed = std::strtol(text.c_str(), &end, 10);  // NOLINT
  if (end == text.c_str() || *end != '\0' || parsed < low || parsed > high) {
    return false;
  }
  *value = static_cast<int>(parsed);
  return true;
}

// Returns 0 to continue, 1 for --help, -1 on a bad argument.
int ParseArgs(int argc, char** argv, Options* options) {
  const std::vector<std::string> kStages = {"gray", "blur", "edges", "binary",
                                            "equalized"};
  for (int i = 1; i < argc; ++i) {
    std::string flag = argv[i];
    std::string value;
    const size_t equals = flag.find('=');
    if (equals != std::string::npos) {
      value = flag.substr(equals + 1);
      flag = flag.substr(0, equals);
    }
    auto next_value = [&](std::string* out) {
      if (!value.empty()) {
        *out = value;
        return true;
      }
      if (i + 1 >= argc) return false;
      *out = argv[++i];
      return true;
    };
    std::string text;
    bool ok = true;
    if (flag == "--help" || flag == "-h") {
      return 1;
    } else if (flag == "--input") {
      ok = next_value(&options->input_dir);
    } else if (flag == "--output") {
      ok = next_value(&options->output_dir);
    } else if (flag == "--save") {
      ok = next_value(&text);
      if (ok) {
        options->save_stages.clear();
        for (const std::string& stage : SplitCommaList(text)) {
          if (stage == "all") {
            options->save_stages = kStages;
          } else if (stage == "none") {
            options->save_stages.clear();
          } else if (std::find(kStages.begin(), kStages.end(), stage) !=
                     kStages.end()) {
            options->save_stages.push_back(stage);
          } else {
            std::fprintf(stderr, "Unknown stage '%s'\n", stage.c_str());
            return -1;
          }
        }
      }
    } else if (flag == "--threshold") {
      ok = next_value(&text) && ParseInt(text, 0, 255, &options->threshold);
    } else if (flag == "--max-images") {
      ok = next_value(&text) &&
           ParseInt(text, 0, 1 << 30, &options->max_images);
    } else if (flag == "--repeat") {
      ok = next_value(&text) && ParseInt(text, 1, 1000, &options->repeat);
    } else if (flag == "--montages") {
      ok = next_value(&text) &&
           ParseInt(text, 0, 1 << 30, &options->montage_count);
    } else if (flag == "--device") {
      ok = next_value(&text) && ParseInt(text, 0, 64, &options->device);
    } else if (flag == "--verify") {
      options->verify = true;
    } else if (flag == "--no-npp") {
      options->use_npp = false;
    } else if (flag == "--quiet") {
      options->quiet = true;
    } else {
      std::fprintf(stderr, "Unknown option '%s'\n", argv[i]);
      return -1;
    }
    if (!ok) {
      std::fprintf(stderr, "Missing or invalid value for %s\n", flag.c_str());
      return -1;
    }
  }
  return 0;
}

const std::vector<uint8_t>& StageData(const StageOutputs& outputs,
                                      const std::string& stage) {
  if (stage == "gray") return outputs.gray;
  if (stage == "blur") return outputs.blur;
  if (stage == "edges") return outputs.edges;
  if (stage == "binary") return outputs.binary;
  return outputs.equalized;
}

// Box-filter downscale of one channel of a tightly packed image by an
// integer |factor|, writing into an RGB canvas at (left, top).
void PastePanel(const uint8_t* src, int width, int height, int channels,
                int channel, int factor, Image* canvas, int left, int top,
                int canvas_channel) {
  const int out_width = width / factor;
  const int out_height = height / factor;
  for (int y = 0; y < out_height; ++y) {
    for (int x = 0; x < out_width; ++x) {
      int sum = 0;
      for (int dy = 0; dy < factor; ++dy) {
        const size_t row = static_cast<size_t>(y * factor + dy) * width;
        for (int dx = 0; dx < factor; ++dx) {
          sum += src[(row + x * factor + dx) * channels + channel];
        }
      }
      const size_t out = (static_cast<size_t>(top + y) * canvas->width +
                          left + x) * 3 + canvas_channel;
      canvas->pixels[out] = static_cast<uint8_t>(sum / (factor * factor));
    }
  }
}

// Writes original | gray | blur | edges | binary | equalized side by side.
bool WriteMontage(const std::string& path, const Image& input,
                  const StageOutputs& outputs, std::string* error) {
  const int largest = std::max(input.width, input.height);
  const int factor = std::max(1, (largest + kMontagePanelSize - 1) /
                                     kMontagePanelSize);
  const int panel_width = input.width / factor;
  const int panel_height = input.height / factor;
  const std::vector<const std::vector<uint8_t>*> stages = {
      &outputs.gray, &outputs.blur, &outputs.edges, &outputs.binary,
      &outputs.equalized};
  const int panels = 1 + static_cast<int>(stages.size());

  Image canvas;
  canvas.width = panels * panel_width + (panels + 1) * kMontageGap;
  canvas.height = panel_height + 2 * kMontageGap;
  canvas.channels = 3;
  canvas.pixels.assign(canvas.RowBytes() * canvas.height, 255);

  int left = kMontageGap;
  for (int c = 0; c < 3; ++c) {
    PastePanel(input.pixels.data(), input.width, input.height,
               input.channels, input.channels == 3 ? c : 0, factor, &canvas,
               left, kMontageGap, c);
  }
  for (const std::vector<uint8_t>* stage : stages) {
    left += panel_width + kMontageGap;
    for (int c = 0; c < 3; ++c) {
      PastePanel(stage->data(), input.width, input.height, 1, 0, factor,
                 &canvas, left, kMontageGap, c);
    }
  }
  return WritePnm(path, canvas, error);
}

struct VerifyResult {
  bool pass = true;
  double cpu_ms = 0.0;
  int gray_diff = 0;
  int blur_diff = 0;
  int edges_diff = 0;
  int binary_diff = 0;
  int equalized_diff = 0;
};

// Re-runs every stage on the CPU. Stages that use the custom kernels must
// match exactly (each is fed the GPU output of the previous stage so errors
// do not cascade). NPP stages use NPP's own rounding/coefficients, so their
// difference to the CPU approximation is reported but not judged.
VerifyResult Verify(const Image& input, const StageOutputs& gpu,
                    int threshold, bool npp_used) {
  VerifyResult result;
  const int w = input.width;
  const int h = input.height;
  std::vector<uint8_t> gray;
  std::vector<uint8_t> blur;
  std::vector<uint8_t> edges;
  std::vector<uint8_t> binary;
  std::vector<uint8_t> equalized;

  // Timed, self-contained CPU pipeline (for the speed-up figure).
  const auto start = std::chrono::steady_clock::now();
  if (input.channels == 3) {
    CpuRgbToGray(input.pixels.data(), w, h, &gray);
  } else {
    gray = input.pixels;
  }
  CpuGaussian5x5(gray.data(), w, h, &blur);
  CpuSobelMagnitude(blur.data(), w, h, &edges);
  CpuThreshold(edges.data(), w, h, threshold, &binary);
  CpuEqualizeHistogram(gray.data(), w, h, &equalized);
  const auto stop = std::chrono::steady_clock::now();
  result.cpu_ms =
      std::chrono::duration<double, std::milli>(stop - start).count();

  // Stage-by-stage comparison.
  result.gray_diff = MaxAbsDifference(gray, gpu.gray);
  CpuGaussian5x5(gpu.gray.data(), w, h, &blur);
  result.blur_diff = MaxAbsDifference(blur, gpu.blur);
  CpuSobelMagnitude(gpu.blur.data(), w, h, &edges);
  result.edges_diff = MaxAbsDifference(edges, gpu.edges);
  CpuThreshold(gpu.edges.data(), w, h, threshold, &binary);
  result.binary_diff = MaxAbsDifference(binary, gpu.binary);
  CpuEqualizeHistogram(gpu.gray.data(), w, h, &equalized);
  result.equalized_diff = MaxAbsDifference(equalized, gpu.equalized);

  const bool gray_by_npp = npp_used && input.channels == 3;
  if (!gray_by_npp && result.gray_diff != 0) result.pass = false;
  if (gray_by_npp && result.gray_diff > 2) result.pass = false;
  if (!npp_used && result.blur_diff != 0) result.pass = false;
  if (result.edges_diff != 0 || result.binary_diff != 0 ||
      result.equalized_diff != 0) {
    result.pass = false;
  }
  return result;
}

void PrintDeviceInfo(int device, bool use_npp) {
  cudaDeviceProp properties;
  if (cudaGetDeviceProperties(&properties, device) != cudaSuccess) return;
  int runtime_version = 0;
  int driver_version = 0;
  cudaRuntimeGetVersion(&runtime_version);
  cudaDriverGetVersion(&driver_version);
  std::printf("GPU %d: %s, compute capability %d.%d, %d SMs, %.1f GiB\n",
              device, properties.name, properties.major, properties.minor,
              properties.multiProcessorCount,
              properties.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
  std::printf("CUDA runtime %d.%d, driver %d.%d, NPP %s (%s)\n",
              runtime_version / 1000, (runtime_version % 1000) / 10,
              driver_version / 1000, (driver_version % 1000) / 10,
              NppVersionString().c_str(),
              use_npp ? "used for gray + blur" : "not used");
}

int Run(const Options& options) {
  std::string error;
  int device_count = 0;
  const cudaError_t status = cudaGetDeviceCount(&device_count);
  if (status != cudaSuccess || device_count == 0) {
    std::fprintf(stderr, "No CUDA device available: %s\n",
                 cudaGetErrorString(status));
    return EXIT_FAILURE;
  }
  if (options.device >= device_count) {
    std::fprintf(stderr, "Device %d does not exist (%d found)\n",
                 options.device, device_count);
    return EXIT_FAILURE;
  }
  const bool use_npp = options.use_npp && NppAvailable();
  if (options.use_npp && !NppAvailable()) {
    std::printf("NPP not linked (built with USE_NPP=0): using custom "
                "kernels for every stage.\n");
  }
  PrintDeviceInfo(options.device, use_npp);

  std::vector<std::string> paths;
  if (!ListPnmFiles(options.input_dir, &paths, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return EXIT_FAILURE;
  }
  if (options.max_images > 0 &&
      static_cast<int>(paths.size()) > options.max_images) {
    paths.resize(options.max_images);
  }
  if (paths.empty()) {
    std::fprintf(stderr, "No .pgm/.ppm images found in %s\n",
                 options.input_dir.c_str());
    return EXIT_FAILURE;
  }

  for (const std::string& stage : options.save_stages) {
    if (!MakeDirectories(options.output_dir + "/" + stage, &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return EXIT_FAILURE;
    }
  }
  const std::string montage_dir = options.output_dir + "/before_after";
  if (!MakeDirectories(montage_dir, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return EXIT_FAILURE;
  }
  const std::string csv_path = options.output_dir + "/results.csv";
  std::ofstream csv(csv_path);
  csv << "pass,image,width,height,channels,upload_ms,gpu_compute_ms,"
         "download_ms,cpu_ms,verified,max_diff_gray,max_diff_blur,"
         "max_diff_edges,max_diff_binary,max_diff_equalized\n";

  GpuPipeline pipeline;
  if (!pipeline.Init(options.device, use_npp, &error)) {
    std::fprintf(stderr, "Pipeline init failed: %s\n", error.c_str());
    return EXIT_FAILURE;
  }

  std::printf("Processing %zu images from %s, %d pass(es), threshold %d\n",
              paths.size(), options.input_dir.c_str(), options.repeat,
              options.threshold);

  double total_megapixels = 0.0;
  double total_upload_ms = 0.0;
  double total_compute_ms = 0.0;
  double total_download_ms = 0.0;
  double total_cpu_ms = 0.0;
  double verified_gpu_ms = 0.0;
  int processed = 0;
  int failures = 0;
  int verified = 0;
  int verify_failures = 0;
  int largest_width = 0;
  int largest_height = 0;
  const auto wall_start = std::chrono::steady_clock::now();

  // Montages are spread evenly over the batch, not just the first files.
  const size_t montage_stride =
      options.montage_count > 0
          ? std::max<size_t>(1, paths.size() / options.montage_count)
          : 1;
  StageOutputs outputs;
  Image image;
  for (int pass = 0; pass < options.repeat; ++pass) {
    for (size_t index = 0; index < paths.size(); ++index) {
      const std::string& path = paths[index];
      const std::string stem = FileStem(path);
      if (!ReadPnm(path, &image, &error)) {
        std::fprintf(stderr, "skip: %s\n", error.c_str());
        ++failures;
        continue;
      }
      StageTimings timings;
      if (!pipeline.Process(image, options.threshold, &outputs, &timings,
                            &error)) {
        std::fprintf(stderr, "GPU failure on %s: %s\n", path.c_str(),
                     error.c_str());
        ++failures;
        continue;
      }
      ++processed;
      total_megapixels += image.NumPixels() / 1.0e6;
      total_upload_ms += timings.upload_ms;
      total_compute_ms += timings.compute_ms;
      total_download_ms += timings.download_ms;
      if (image.width * image.height > largest_width * largest_height) {
        largest_width = image.width;
        largest_height = image.height;
      }

      const bool first_pass = pass == 0;
      if (first_pass) {
        for (const std::string& stage : options.save_stages) {
          Image result;
          result.width = image.width;
          result.height = image.height;
          result.channels = 1;
          result.pixels = StageData(outputs, stage);
          if (!WritePnm(options.output_dir + "/" + stage + "/" + stem +
                            ".pgm",
                        result, &error)) {
            std::fprintf(stderr, "%s\n", error.c_str());
          }
        }
        const bool montage_slot = options.montage_count > 0 &&
                                  index % montage_stride == 0 &&
                                  index / montage_stride <
                                      static_cast<size_t>(
                                          options.montage_count);
        if (montage_slot &&
            !WriteMontage(montage_dir + "/" + stem + "_before_after.ppm",
                          image, outputs, &error)) {
          std::fprintf(stderr, "%s\n", error.c_str());
        }
      }

      VerifyResult check;
      const bool do_verify = options.verify && first_pass;
      if (do_verify) {
        check = Verify(image, outputs, options.threshold, use_npp);
        ++verified;
        if (!check.pass) ++verify_failures;
        total_cpu_ms += check.cpu_ms;
        verified_gpu_ms += timings.compute_ms;
      }

      csv << pass << "," << stem << "," << image.width << ","
          << image.height << "," << image.channels << ","
          << timings.upload_ms << "," << timings.compute_ms << ","
          << timings.download_ms << ",";
      if (do_verify) {
        csv << check.cpu_ms << "," << (check.pass ? "PASS" : "FAIL") << ","
            << check.gray_diff << "," << check.blur_diff << ","
            << check.edges_diff << "," << check.binary_diff << ","
            << check.equalized_diff << "\n";
      } else {
        csv << ",,,,,,\n";
      }

      if (!options.quiet) {
        std::printf("[pass %d] %4zu/%zu %-22s %4dx%-4d c=%d  up %6.3f ms  "
                    "gpu %6.3f ms  down %6.3f ms",
                    pass + 1, index + 1, paths.size(),
                    (stem + (image.channels == 3 ? ".ppm" : ".pgm")).c_str(),
                    image.width, image.height, image.channels,
                    timings.upload_ms, timings.compute_ms,
                    timings.download_ms);
        if (do_verify) {
          std::printf("  cpu %8.3f ms  verify %s (max diff g%d b%d e%d t%d "
                      "q%d)",
                      check.cpu_ms, check.pass ? "PASS" : "FAIL",
                      check.gray_diff, check.blur_diff, check.edges_diff,
                      check.binary_diff, check.equalized_diff);
        }
        std::printf("\n");
      }
    }
  }
  const double wall_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - wall_start)
                             .count();

  std::printf("\n========== Summary ==========\n");
  std::printf("Images processed      : %d (%zu unique x %d pass(es)), "
              "%d failure(s)\n",
              processed, paths.size(), options.repeat, failures);
  std::printf("Pixels processed      : %.2f megapixels (largest image "
              "%dx%d)\n",
              total_megapixels, largest_width, largest_height);
  std::printf("GPU upload total      : %.3f ms\n", total_upload_ms);
  std::printf("GPU compute total     : %.3f ms (6 stages, %.1f MPix/s)\n",
              total_compute_ms,
              total_compute_ms > 0.0
                  ? total_megapixels / (total_compute_ms / 1000.0)
                  : 0.0);
  std::printf("GPU download total    : %.3f ms\n", total_download_ms);
  std::printf("Wall time (incl. I/O) : %.1f ms\n", wall_ms);
  if (verified > 0) {
    std::printf("CPU reference total   : %.3f ms for %d images -> GPU "
                "compute speed-up %.1fx\n",
                total_cpu_ms, verified,
                verified_gpu_ms > 0.0 ? total_cpu_ms / verified_gpu_ms : 0.0);
    std::printf("Verification          : %d/%d images PASS\n",
                verified - verify_failures, verified);
  }
  std::string saved;
  for (const std::string& stage : options.save_stages) {
    if (!saved.empty()) saved += ",";
    saved += stage;
  }
  std::printf("Outputs               : %s/{%s}, montages in %s, CSV %s\n",
              options.output_dir.c_str(),
              saved.empty() ? "none" : saved.c_str(), montage_dir.c_str(),
              csv_path.c_str());
  return (failures == 0 && verify_failures == 0) ? EXIT_SUCCESS
                                                 : EXIT_FAILURE;
}

}  // namespace
}  // namespace imgproc

int main(int argc, char** argv) {
  imgproc::Options options;
  const int parse_result = imgproc::ParseArgs(argc, argv, &options);
  if (parse_result != 0) {
    std::fputs(imgproc::kUsage, parse_result > 0 ? stdout : stderr);
    return parse_result > 0 ? EXIT_SUCCESS : EXIT_FAILURE;
  }
  return imgproc::Run(options);
}
