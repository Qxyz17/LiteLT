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
  float next();
};
class Trainer {
 public:
  Trainer(LiteLT* m, std::vector<std::vector<int>> samples, bool nar);
  void run(int epochs, int batch, float lr, int warmup, int totalSteps,
           int logEvery, const std::string& outPath);
  float eval(int batch);
 private:
  LiteLT* m_;
  std::vector<std::vector<int>> train_, val_;
  bool nar_;
  void make_batch(const std::vector<int>& idxs, Ids& src, Ids& tgt);
  std::vector<int> shuffle_;
  size_t cursor_ = 0;
};
}  // namespace litelt
