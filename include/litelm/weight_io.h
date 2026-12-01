#pragma once
#include <string>
#include "model.h"
namespace litelm {
struct WeightIO {
  static bool save(const LiteLM& m, const std::string& path);
  static bool load(LiteLM& m, const std::string& path);   // 读文件 + 拷入参数（全平台）
  static bool read_cfg(Config& c, const std::string& path);
};
}  // namespace litelm
