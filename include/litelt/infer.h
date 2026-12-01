#pragma once
#include <vector>

#include "model.h"

namespace litelt {

// KV Cache 增量推理器（自回归路径）
class Inferer {
 public:
  explicit Inferer(LiteLT& m);

  void begin(const Ids& src);                       // 编码 + 预计算交叉 K/V
  const float* step(int pos, int token);             // 单 token 前向，返回 V 维 logits
  std::vector<int> generate_ar(int maxTokens, int eos = TOK_EOS);
  std::vector<int> generate_nar(int length, int rounds);  // Mask-Predict 并行解码

 private:
  LiteLT& m_;
  Tensor encOut_;
  int S_ = 0;
  std::vector<uint8_t> srcValid_;

  // 每层解码器缓存
  struct SelfKV { Tensor k, v; int len = 0; };        // (H, max_len, dh)
  std::vector<SelfKV> self_;
  std::vector<Tensor> cK_, cV_;                      // (H, S, dh) 每层交叉 K/V
  std::vector<float> logits_;
};

}  // namespace litelt
