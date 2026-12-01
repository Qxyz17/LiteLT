#pragma once
#include <string>
#include <vector>
#include "dialog.h"
#include "infer.h"
#include "model.h"
namespace litelm {
struct AdamW {
  float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f, wd = 0.01f;
  long t = 0;
  void step(ParamRegistry& reg, float lr);
};
struct LRSched {  // warmup + cosine decay；constant=true 时 warmup 后恒定 lr（短程试跑用）
  float base, min_lr = 1e-6f; int warmup, total, step_ = 0; bool constant = false;
  float next();
};
// 编码器输入：[<user>] + bytes（超长保留头 60 + 尾 140，中间 \n）
std::vector<int> encode_user(const std::vector<uint8_t>& u);
// 解码器目标：bytes + [<eos>]
std::vector<int> encode_reply(const std::vector<uint8_t>& r);
struct GreedyResult {
  std::vector<int> ids;      // 不含结尾 <eos>
  bool hit_eos = false;
};
GreedyResult greedy_decode(Inferer& inf, const Ids& src, int maxTokens);
class Trainer {
 public:
  Trainer(LiteLM* m, std::vector<DlgSample> samples, bool nar);
  // totalTokens 到达即停；每 ckptEvery token 存一次 ckptPrefix.tNN.NNM.litelt
  // constLr=true：warmup 后恒定 lr，不做 cosine 衰减（短程冒烟必须这样，见教训汇编）
  void run(int batch, float lr, int warmup, long long totalTokens, int logEvery,
           const std::string& outPath, long long ckptEvery = 0,
           const std::string& ckptPrefix = "", bool constLr = false);
  float eval_loss(int batch, int maxBatches = 8);
  long long tokens() const { return tokens_; }
  const std::vector<DlgSample>& val() const { return val_; }
 private:
  LiteLM* m_;
  std::vector<DlgSample> train_, val_;
  bool nar_;
  long long tokens_ = 0;
  void make_batch(const std::vector<DlgSample>& pool, const std::vector<int>& idxs,
                  Ids& src, Ids& tgt);
  std::vector<int> order_;
};
}  // namespace litelm
