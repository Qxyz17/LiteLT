// 验证 PAD loss MASK（接手文档 §4.3：loss 覆盖 |R|+1 位，PAD 目标位 MASK 不计损，强制常开）。
// 三条判据（只比标量 loss 不够，必须比梯度）：
//   ① 标量口径：batch 的 loss = 各样本单独 loss 按有效位数的加权平均
//   ② 梯度零贡献：「A 单独」与「A + 一行目标全 PAD 的 B」逐参数梯度一致
//   ③ 梯度可加性：grad(A)+grad(B) = grad([A,B] 同 batch)，即右填充不产生梯度
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include "litelm/model.h"
using namespace litelm;
static float run(LiteLM& m, const Ids& src, const Ids& tgt, RNG& rng) {
  m.reg.zero_grad();
  return m.train_batch(src, tgt, false, rng);
}
static std::vector<float> grab_grads(const LiteLM& m) {
  std::vector<float> v;
  for (auto& p : m.reg.ps) v.insert(v.end(), p->g.d.begin(), p->g.d.end());
  return v;
}
static float maxDiff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return 1e30f;
  float d = 0.f;
  for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
  return d;
}
static float maxAbs(const std::vector<float>& a) {
  float d = 0.f;
  for (float x : a) d = std::max(d, std::fabs(x));
  return d;
}
int main() {
  Config c{.vocab = 260, .d_model = 24, .max_len = 32, .n_heads = 2,
           .d_ff = 32, .n_enc = 1, .n_dec = 1, .window = 6, .n_global = 1,
           .feat = 8, .dropout = 0.f, .mask_ratio = 0.15f, .nar_rounds = 1};
  LiteLM m(c);
  // 样本 A：user 5 字节、reply 8 字节（目标 9 位）；样本 B：user 3 字节、reply 3 字节（目标 4 位）
  auto mk = [](Ids& s, Ids& t, int row, int ul, int rl) {
    s.at(row, 0) = TOK_USER;
    for (int i = 0; i < ul; ++i) s.at(row, 1 + i) = 'a' + i;
    for (int i = 0; i < rl; ++i) t.at(row, i) = 'x' + i;
    t.at(row, rl) = TOK_EOS;
  };
  Ids sA(1, 6), tA(1, 9); mk(sA, tA, 0, 5, 8);
  Ids sB(1, 4), tB(1, 4); mk(sB, tB, 0, 3, 3);
  const int nA = 9, nB = 4;   // |R|+1

  RNG r1(5);
  float lossA = run(m, sA, tA, r1);
  std::vector<float> gA = grab_grads(m);
  RNG rb(5);
  float lossB = run(m, sB, tB, rb);
  std::vector<float> gB = grab_grads(m);
  // loss 是「有效位平均」，所以梯度可加性要按有效位权重缩放：grad(batch) ≈ (nA*gA + nB*gB)/(nA+nB)
  std::vector<float> gSum(gA.size());
  for (size_t i = 0; i < gA.size(); ++i)
    gSum[i] = (gA[i] * nA + gB[i] * nB) / (float)(nA + nB);

  // 合并到同一 batch：B 右填充到 A 的宽度
  Ids s2(2, 6), t2(2, 9);
  std::fill(s2.v.begin(), s2.v.end(), TOK_PAD);
  std::fill(t2.v.begin(), t2.v.end(), TOK_PAD);
  for (int j = 0; j < 6; ++j) s2.at(0, j) = sA.at(0, j);
  for (int j = 0; j < 9; ++j) t2.at(0, j) = tA.at(0, j);
  for (int j = 0; j < 4; ++j) s2.at(1, j) = sB.at(0, j);
  for (int j = 0; j < 4; ++j) t2.at(1, j) = tB.at(0, j);
  RNG r2(5);
  float lossAB = run(m, s2, t2, r2);
  std::vector<float> gAB = grab_grads(m);

  // ① 标量：加权平均
  float expect = (lossA * nA + lossB * nB) / (float)(nA + nB);
  float dLoss = std::fabs(lossAB - expect);
  // ③ 梯度可加性
  float scaleG = std::max(maxAbs(gSum), 1e-6f);
  float dAdd = maxDiff(gAB, gSum) / scaleG;

  // ② 全 PAD 目标行：loss 与梯度都必须回到 A 单独
  Ids t3 = t2;
  for (int j = 0; j < 9; ++j) t3.at(1, j) = TOK_PAD;
  RNG r3(5);
  float lossAp = run(m, s2, t3, r3);
  std::vector<float> gAp = grab_grads(m);
  float dPadLoss = std::fabs(lossAp - lossA);
  float dPadGrad = maxDiff(gAp, gA);

  std::printf("loss(A)=%.6f loss(B)=%.6f loss(batch)=%.6f expect=%.6f diff=%.2e\n",
              lossA, lossB, lossAB, expect, dLoss);
  std::printf("grad additivity:    rel diff=%.2e (tolerance 1e-4)\n", dAdd);
  std::printf("all-PAD row:        loss diff=%.2e  grad max diff=%.2e\n", dPadLoss, dPadGrad);
  bool ok = dLoss < 1e-5f && dAdd < 1e-4f && dPadLoss < 1e-5f && dPadGrad < 1e-6f;
  std::printf(ok ? "MASK CHECK PASS\n" : "MASK CHECK FAIL\n");
  return ok ? 0 : 1;
}
