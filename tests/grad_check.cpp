#include <cmath>
#include <cstdio>
#include <vector>

#include "litelt/model.h"

using namespace litelt;

int main() {
  Config c{.vocab = 16, .d_model = 16, .max_len = 6, .n_heads = 2,
           .d_ff = 24, .n_enc = 1, .n_dec = 1, .window = 3, .n_global = 1,
           .feat = 8, .dropout = 0.f, .mask_ratio = 0.5f, .nar_rounds = 1};
  LiteLT m(c);
  RNG rng(7);
  Ids src(2, 5), tgt(2, 6);
  for (int b = 0; b < 2; ++b) {
    for (int s = 0; s + 1 < 5; ++s) src.at(b, s) = rng.randint(5, 15);
    src.at(b, 4) = TOK_PAD;
    for (int t = 0; t < 5; ++t) tgt.at(b, t) = src.at(b, t);
    tgt.at(b, 5) = TOK_PAD;
  }

  // 每次评估都用同一 seed 重放 RNG：NAR 的 mask 抽样（以及 dropout）在两次
  // 前向里必须完全一致，否则有限差分的分子是两个不同函数之差，数值梯度无意义。
  auto eval = [&]() {
    RNG r(7);
    return m.train_batch(src, tgt, true, r);
  };

  m.reg.zero_grad();
  float loss0 = eval();

  // 解析梯度必须在任何额外前向之前快照，否则会被重复累加
  std::vector<std::vector<float>> gsave;
  for (auto& p : m.reg.ps) gsave.push_back(p->g.d);

  // 差分步长的取舍：loss 是 float32（量级 ~2.7，ULP≈2.4e-7），步长 1e-3 时
  // 差分噪声约 1e-4；而权重按 N(0,0.02) 初始化，步长 1e-2 相当于改动 50%，
  // 截断误差过大。3e-3 是两者之间的折中。
  const float eps = 3e-3f;
  const float noise = 2.5e-7f / (2 * eps);   // 差分能分辨的最小梯度
  float maxRel = 0.f;
  int nTest = 0, nSkipped = 0, nFail = 0;
  RNG pick(11);
  for (size_t pi = 0; pi < m.reg.ps.size(); ++pi) {
    Param* p = m.reg.ps[pi].get();
    size_t n = p->numel();
    for (int k = 0; k < 2; ++k) {
      size_t idx = pick.next() % n;
      float ana = gsave[pi][idx];
      // 梯度小于差分噪声时，任何比较都只是量化误差，跳过并计数
      if (std::fabs(ana) < 8 * noise) { ++nSkipped; continue; }
      float old = p->w.d[idx];
      p->w.d[idx] = old + eps; float lp = eval();
      p->w.d[idx] = old - eps; float lm = eval();
      p->w.d[idx] = old;
      float num = (lp - lm) / (2 * eps);
      float diff = std::fabs(num - ana);
      float rel = diff / (std::fabs(num) + std::fabs(ana) + 1e-6f);
      // 合成判据：相对容差 + 差分噪声绝对底。只用相对误差会把接近噪声底的
      // 样本判成失败，而这部分差异来自 float32 loss 的量化，不代表梯度算错。
      float tol = 5e-2f * std::max(std::fabs(num), std::fabs(ana)) + 2 * noise;
      if (diff > tol)
        printf("  [%s] idx=%zu num=%.6e ana=%.6e rel=%.3e diff=%.3e > tol=%.3e\n",
               p->name.c_str(), idx, num, ana, rel, diff, tol);
      if (diff > tol) ++nFail;
      maxRel = std::max(maxRel, rel);
      ++nTest;
    }
  }
  printf("loss=%.5f  grad-check: %d sampled (%d skipped below FD resolution), "
         "max rel err = %.2e\n", loss0, nTest, nSkipped, maxRel);
  bool ok = nTest > 0 && nFail == 0;
  printf(ok ? "PASS\n" : "FAIL\n");
  return ok ? 0 : 1;
}
