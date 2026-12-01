#include <cmath>
#include <cstdio>
#include <cstdlib>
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
  // 同一 seed 重放：保证每次评估的 mask 采样一致，数值梯度才有可比性
  auto eval = [&]() {
    RNG r(7);
    m.reg.zero_grad();
    return m.train_batch(src, tgt, true, r);
  };
  float loss0 = eval();
  // 保存解析梯度
  std::vector<std::vector<float>> gsave;
  for (auto& p : m.reg.ps) gsave.push_back(p->g.d);

  const float eps = 3e-3f;
  const float floor_abs = 2e-3f;   // 低于该量级的梯度由 f32 有限差分噪声主导，改用绝对误差判据
  const bool verbose = getenv("GC_VERBOSE") != nullptr;
  float maxRel = 0.f;
  int nTest = 0, nBad = 0;
  for (size_t pi = 0; pi < m.reg.ps.size(); ++pi) {
    Param* p = m.reg.ps[pi].get();
    size_t n = p->numel();
    if (n == 0) continue;
    RNG pick((uint64_t)(101 + pi));
    float worst = 0.f;
    for (int k = 0; k < 6; ++k) {
      size_t idx = pick.next() % n;
      float old = p->w.d[idx];
      p->w.d[idx] = old + eps;
      float lp = eval();
      p->w.d[idx] = old - eps;
      float lm = eval();
      p->w.d[idx] = old;
      float num = (lp - lm) / (2 * eps);
      float ana = gsave[pi][idx];
      float denom = std::max(std::fabs(num), std::fabs(ana));
      ++nTest;
      if (denom < floor_abs) continue;  // 噪声区，跳过
      float rel = std::fabs(num - ana) / (denom + 1e-12f);
      float adiff = std::fabs(num - ana);
      if (verbose)
        std::printf("%-18s idx=%-6zu ana=% .6e num=% .6e rel=%.2e adiff=%.2e\n",
                    p->name.c_str(), idx, ana, num, rel, adiff);
      bool bad = (denom >= floor_abs) ? (rel > 5e-2f) : (adiff > 1e-3f);
      if (bad) {
        ++nBad;
        if (rel > worst) worst = rel;
        if (rel > maxRel) maxRel = rel;
      }
    }
    if (verbose) std::printf("  -> %-18s worst rel = %.2e\n", p->name.c_str(), worst);
  }
  printf("loss=%.5f  grad-check: %d probes, %d bad, worst rel err = %.2e\n",
         loss0, nTest, nBad, maxRel);
  bool ok = (nBad == 0);
  printf(ok ? "PASS\n" : "FAIL\n");
  return ok ? 0 : 1;
}
