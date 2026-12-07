// Copyright 2026 CUDA at Scale course project.
//
// Minimal, dependency-free image and file-system helpers: binary PGM (P5)
// and PPM (P6) reading and writing, directory listing and mkdir -p.

#ifndef SRC_IMAGE_IO_H_
#define SRC_IMAGE_IO_H_

#include <cstdint>
#include <string>
#include <vector>

namespace imgproc {

// A host image with tightly packed rows (pitch == width * channels).
struct Image {
  int width = 0;
  int height = 0;
  int channels = 0;  // 1 = gray (PGM), 3 = RGB (PPM).
  std::vector<uint8_t> pixels;

  size_t RowBytes() const { return static_cast<size_t>(width) * channels; }
  size_t NumPixels() const {
    return static_cast<size_t>(width) * static_cast<size_t>(height);
  }
};

// Reads a binary 8-bit PGM (P5) or PPM (P6). Returns false and fills
// |error| on failure.
bool ReadPnm(const std::string& path, Image* image, std::string* error);

// Writes |image| as PGM (1 channel) or PPM (3 channels).
bool WritePnm(const std::string& path, const Image& image,
              std::string* error);

// Returns the sorted paths of all .pgm/.ppm files directly inside |dir|.
bool ListPnmFiles(const std::string& dir, std::vector<std::string>* paths,
                  std::string* error);

// Creates |dir| and all missing parents (like mkdir -p).
bool MakeDirectories(const std::string& dir, std::string* error);

// "data/input/boat_512.pgm" -> "boat_512".
std::string FileStem(const std::string& path);

}  // namespace imgproc

#endif  // SRC_IMAGE_IO_H_
