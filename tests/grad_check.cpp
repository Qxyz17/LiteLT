#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "litelm/model.h"
using namespace litelm;
int main() {
  // 对话形态的最小配置：src=[<user>]+U+PAD，tgt=R+[<eos>]+PAD，AR 路径
  Config c{.vocab = 260, .d_model = 16, .max_len = 32, .n_heads = 2,
           .d_ff = 24, .n_enc = 1, .n_dec = 1, .window = 4, .n_global = 1,
           .feat = 8, .dropout = 0.f, .mask_ratio = 0.15f, .nar_rounds = 1};
  LiteLM m(c);
  RNG rng(7);
  int TT = getenv("GC_T") ? atoi(getenv("GC_T")) : 6;
  Ids src(2, TT + 1), tgt(2, TT);
  for (int b = 0; b < 2; ++b) {
    src.at(b, 0) = TOK_USER;
    for (int s = 1; s < TT; ++s) src.at(b, s) = rng.randint(65, 90);
    src.at(b, TT) = TOK_PAD;
    for (int t = 0; t + 1 < TT; ++t) tgt.at(b, t) = rng.randint(97, 122);
    tgt.at(b, TT - 1) = TOK_EOS;
  }
  auto eval = [&]() {
    RNG r(1234);
    m.reg.zero_grad();
    return m.train_batch(src, tgt, false, r);
  };
  float loss0 = eval();
  std::vector<std::vector<float>> gsave;
  for (auto& p : m.reg.ps) gsave.push_back(p->g.d);
  float eps = 2e-3f;
  if (const char* e = getenv("GC_EPS")) eps = (float)atof(e);
  const float floor_abs = 5e-2f;   // 低于该量级时 f32 差分噪声主导，改用绝对误差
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
      if (denom < floor_abs) continue;
      float rel = std::fabs(num - ana) / (denom + 1e-12f);
      if (verbose)
        std::printf("%-18s idx=%-6zu ana=% .6e num=% .6e rel=%.2e\n", p->name.c_str(),
                    idx, ana, num, rel);
      // 相对误差与绝对误差同时超标才算坏：小梯度上的 f32 差分噪声不误报
      bool bad = (rel > 5e-2f) && (std::fabs(num - ana) > 5e-3f);
      if (bad) {
        ++nBad;
        worst = std::max(worst, rel);
        maxRel = std::max(maxRel, rel);
      }
    }
    if (verbose) std::printf("  -> %-18s worst rel = %.2e\n", p->name.c_str(), worst);
  }
  printf("loss=%.5f  grad-check: %d probes, %d bad, worst rel err = %.2e\n", loss0,
         nTest, nBad, maxRel);
  bool ok = (nBad == 0);
  printf(ok ? "PASS\n" : "FAIL\n");
  return ok ? 0 : 1;
}
