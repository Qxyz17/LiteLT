// 单步训练基准：固定形状（S=203/T=65，即最长样本）下测 train_batch 的耗时，
// 用来比较 gemm 实现与 OpenMP 线程数，避免 300K 冒烟里「chunk 内按长度排序」造成的
// 1.5~13 s/步波动干扰。
// 用法： step_bench [steps] [S] [T]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "litelm/model.h"
using namespace litelm;
int main(int argc, char** argv) {
  int steps = argc > 1 ? std::atoi(argv[1]) : 10;
  int S = argc > 2 ? std::atoi(argv[2]) : 203;
  int T = argc > 3 ? std::atoi(argv[3]) : 65;
  int B = 8;
  Config c;
  c.vocab = 260; c.d_model = 384; c.max_len = 256; c.n_heads = 8; c.d_ff = 1536;
  c.n_enc = 5; c.n_dec = 5; c.window = 96; c.n_global = 4; c.feat = 32;
  c.dropout = 0.1f;
  LiteLM m(c);
  RNG rng(7);
  Ids src(B, S), tgt(B, T);
  for (int b = 0; b < B; ++b) {
    src.at(b, 0) = TOK_USER;
    for (int s = 1; s < S; ++s) src.at(b, s) = rng.randint(32, 126);
    for (int t = 0; t < T - 1; ++t) tgt.at(b, t) = rng.randint(32, 126);
    tgt.at(b, T - 1) = TOK_EOS;
  }
  // 预热 2 步
  for (int i = 0; i < 2; ++i) { m.reg.zero_grad(); m.train_batch(src, tgt, false, rng); }
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < steps; ++i) {
    m.reg.zero_grad();
    m.train_batch(src, tgt, false, rng);
  }
  double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("step_bench B=%d S=%d T=%d steps=%d  %.3f s/step  (%.1f tok/s)\n", B, S, T,
              steps, el / steps, (double)steps * (S + T) * B / el);
  return 0;
}
