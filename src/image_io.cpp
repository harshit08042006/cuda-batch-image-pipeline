// Copyright 2026 CUDA at Scale course project.

#include "src/image_io.h"

#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace imgproc {
namespace {

// Skips whitespace and '#' comments in a PNM header.
void SkipWhitespaceAndComments(std::istream* in) {
  while (in->good()) {
    const int c = in->peek();
    if (c == '#') {
      std::string ignored;
      std::getline(*in, ignored);
    } else if (std::isspace(c)) {
      in->get();
    } else {
      return;
    }
  }
}

bool ReadHeaderInt(std::istream* in, int* value) {
  SkipWhitespaceAndComments(in);
  *in >> *value;
  return !in->fail();
}

bool HasSuffix(const std::string& text, const std::string& suffix) {
  if (text.size() < suffix.size()) return false;
  return std::equal(suffix.rbegin(), suffix.rend(), text.rbegin(),
                    [](char a, char b) {
                      return std::tolower(static_cast<unsigned char>(a)) ==
                             std::tolower(static_cast<unsigned char>(b));
                    });
}

}  // namespace

bool ReadPnm(const std::string& path, Image* image, std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *error = "cannot open " + path;
    return false;
  }
  char magic[2] = {0, 0};
  in.read(magic, 2);
  if (!in || magic[0] != 'P' || (magic[1] != '5' && magic[1] != '6')) {
    *error = path + ": only binary PGM (P5) and PPM (P6) are supported";
    return false;
  }
  int width = 0;
  int height = 0;
  int max_value = 0;
  if (!ReadHeaderInt(&in, &width) || !ReadHeaderInt(&in, &height) ||
      !ReadHeaderInt(&in, &max_value)) {
    *error = path + ": malformed header";
    return false;
  }
  if (width <= 0 || height <= 0 || max_value <= 0 || max_value > 255) {
    *error = path + ": unsupported size or bit depth";
    return false;
  }
  in.get();  // Exactly one whitespace character precedes the raster.
  image->width = width;
  image->height = height;
  image->channels = magic[1] == '5' ? 1 : 3;
  image->pixels.resize(image->RowBytes() * height);
  in.read(reinterpret_cast<char*>(image->pixels.data()),
          static_cast<std::streamsize>(image->pixels.size()));
  if (in.gcount() != static_cast<std::streamsize>(image->pixels.size())) {
    *error = path + ": truncated pixel data";
    return false;
  }
  return true;
}

bool WritePnm(const std::string& path, const Image& image,
              std::string* error) {
  if (image.channels != 1 && image.channels != 3) {
    *error = path + ": can only write 1- or 3-channel images";
    return false;
  }
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    *error = "cannot create " + path;
    return false;
  }
  out << (image.channels == 1 ? "P5" : "P6") << "\n"
      << image.width << " " << image.height << "\n255\n";
  out.write(reinterpret_cast<const char*>(image.pixels.data()),
            static_cast<std::streamsize>(image.pixels.size()));
  if (!out) {
    *error = "failed writing " + path;
    return false;
  }
  return true;
}

bool ListPnmFiles(const std::string& dir, std::vector<std::string>* paths,
                  std::string* error) {
  DIR* handle = opendir(dir.c_str());
  if (handle == nullptr) {
    *error = "cannot open directory " + dir + ": " + std::strerror(errno);
    return false;
  }
  paths->clear();
  while (struct dirent* entry = readdir(handle)) {
    const std::string name = entry->d_name;
    if (name.empty() || name[0] == '.') continue;
    if (HasSuffix(name, ".pgm") || HasSuffix(name, ".ppm")) {
      paths->push_back(dir + "/" + name);
    }
  }
  closedir(handle);
  std::sort(paths->begin(), paths->end());
  return true;
}

bool MakeDirectories(const std::string& dir, std::string* error) {
  if (dir.empty()) return true;
  std::string partial;
  size_t start = 0;
  while (start <= dir.size()) {
    size_t slash = dir.find('/', start);
    if (slash == std::string::npos) slash = dir.size();
    partial = dir.substr(0, slash);
    if (!partial.empty() && mkdir(partial.c_str(), 0755) != 0 &&
        errno != EEXIST) {
      *error = "cannot create directory " + partial + ": " +
               std::strerror(errno);
      return false;
    }
    start = slash + 1;
  }
  return true;
}

std::string FileStem(const std::string& path) {
  const size_t slash = path.find_last_of('/');
  std::string name =
      slash == std::string::npos ? path : path.substr(slash + 1);
  const size_t dot = name.find_last_of('.');
  return dot == std::string::npos ? name : name.substr(0, dot);
}

}  // namespace imgproc
