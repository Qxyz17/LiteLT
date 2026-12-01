// 锁死 decoder 目标拼装（接手文档 §4.3 / §4.4 的接口，一处定错全错）。
// 直接断言 build_dec_in 的输出：D_in = <assistant> R，右侧填充区为 PAD，且
// tgt 的有效位数恰为 |R|+1（末位预测 <eos>）。grad_check 只能证明反向匹配自身
// 正向，整体错一位也会 PASS；本测试补上布局本身的直接判据。
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>
#include "litelm/model.h"
using namespace litelm;

static int gFail = 0;
static void expect(int row, int t, int want, int got) {
  if (want != got) {
    std::printf("FAIL row=%d t=%d want=%d got=%d\n", row, t, want, got);
    ++gFail;
  }
}
int main() {
  Config c{};
  c.vocab = 260; c.d_model = 16; c.max_len = 32; c.n_heads = 2; c.d_ff = 24;
  c.n_enc = 1; c.n_dec = 1; c.window = 4; c.n_global = 1; c.feat = 8;
  c.dropout = 0.f;

  // tgt = R + [<eos>] + PAD：row0 R="abc"(3B)，row1 R="z"(1B)
  Ids tgt(2, 6);
  std::fill(tgt.v.begin(), tgt.v.end(), TOK_PAD);
  const char* r0 = "abc";
  for (int i = 0; i < 3; ++i) tgt.at(0, i) = (unsigned char)r0[i];
  tgt.at(0, 3) = TOK_EOS;
  tgt.at(1, 0) = 'z';
  tgt.at(1, 1) = TOK_EOS;

  Ids din;
  build_dec_in(tgt, din);

  // 规格逐位置：D_in = <assistant> + R（填充区 PAD）
  const int want0[6] = {TOK_ASST, 'a', 'b', 'c', TOK_PAD, TOK_PAD};
  const int want1[6] = {TOK_ASST, 'z', TOK_PAD, TOK_PAD, TOK_PAD, TOK_PAD};
  for (int t = 0; t < 6; ++t) { expect(0, t, want0[t], din.at(0, t));
                                expect(1, t, want1[t], din.at(1, t)); }
  if (din.b != 2 || din.t != 6) { std::printf("FAIL shape %dx%d\n", din.b, din.t); ++gFail; }

  // loss 覆盖位数 = |R|+1：数 tgt 里非 PAD 位，并检查末位是 <eos>
  const char* reps[2] = {"abc", "z"};
  for (int b = 0; b < 2; ++b) {
    int nValid = 0, lastValid = -1;
    for (int t = 0; t < 6; ++t)
      if (tgt.at(b, t) != TOK_PAD) { ++nValid; lastValid = t; }
    int wantN = (int)std::string(reps[b]).size() + 1;
    if (nValid != wantN) { std::printf("FAIL row=%d nValid=%d want=%d\n", b, nValid, wantN); ++gFail; }
    if (lastValid < 0 || tgt.at(b, lastValid) != TOK_EOS) {
      std::printf("FAIL row=%d last target is not EOS\n", b); ++gFail;
    }
    // 末位有效目标的输入必须是 R 的最后一个字节（不是 PAD）
    int prev = din.at(b, lastValid);
    int wantPrev = (unsigned char)reps[b][std::string(reps[b]).size() - 1];
    if (prev != wantPrev) { std::printf("FAIL row=%d last decIn=%d want=%d\n", b, prev, wantPrev); ++gFail; }
  }
  // 推理侧同构：手写 <assistant>+R 与 build_dec_in 一致
  {
    Ids t2(1, 5);
    std::fill(t2.v.begin(), t2.v.end(), TOK_PAD);
    for (int i = 0; i < 3; ++i) t2.at(0, i) = (unsigned char)r0[i];
    t2.at(0, 3) = TOK_EOS;
    Ids d2; build_dec_in(t2, d2);
    const int want[5] = {TOK_ASST, 'a', 'b', 'c', TOK_PAD};
    for (int t = 0; t < 5; ++t) expect(0, t, want[t], d2.at(0, t));
  }
  std::printf(gFail ? "LAYOUT CHECK FAIL (%d)\n" : "LAYOUT CHECK PASS\n", gFail);
  return gFail ? 1 : 0;
}
