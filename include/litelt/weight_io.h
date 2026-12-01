#pragma once
#include <string>

#include "model.h"

namespace litelt {

struct WeightIO {
  static bool save(const LiteLT& m, const std::string& path);
  static bool load(LiteLT& m, const std::string& path);   // mmap + 拷入
  static bool read_cfg(Config& c, const std::string& path);
};

}  // namespace litelt
