#pragma once
#include <string>
#include <vector>

#include "model.h"

namespace litelt {

struct AdamW {
  float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f, wd = 0.01f;
  long t = 0;
  void step(ParamRegistry& reg, float lr);
};

struct LRSched {  // warmup + cosine decay
  float base, min_lr = 1e-6f; int warmup, total, step_ = 0;
  float cur = 0.f;   // 本步实际使用的 lr（日志必须打它，不是 base）
  float next();
};

class Trainer {
 public:
  Trainer(LiteLT* m, std::vector<std::vector<int>> samples, bool nar);
  void run(int epochs, int batch, float lr, int warmup, int totalSteps,
           int logEvery, const std::string& outPath);
  // 留出集贪心解码评测：整句完全匹配率 + 逐 token 准确率
  void evaluate(int maxSamples, float* exactMatch, float* tokenAcc);
  float clip_norm = 1.0f;   // 诊断旋钮：默认 1.0（历史最优）

 private:
  LiteLT* m_;
  std::vector<std::vector<int>> train_, val_;
  bool nar_;
  void make_batch(const std::vector<int>& idxs, Ids& src, Ids& tgt);
  std::vector<int> shuffle_;
  size_t cursor_ = 0;
};

}  // namespace litelt
