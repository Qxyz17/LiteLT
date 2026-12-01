#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "litelt/infer.h"
#include "litelt/model.h"
#include "litelt/weight_io.h"

using namespace litelt;

int main(int argc, char** argv) {
  const char* model = "data/model.litelt";
  const char* input = "5 7 9 11";
  bool nar = false;
  int narLen = 0;   // NAR 生成长度；0 表示按输入长度+1（含 EOS）
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--model")) model = argv[++i];
    else if (!strcmp(argv[i], "--input")) input = argv[++i];
    else if (!strcmp(argv[i], "--nar")) nar = true;
    else if (!strcmp(argv[i], "--len")) narLen = atoi(argv[++i]);
  }

  Config c;
  if (!WeightIO::read_cfg(c, model)) { fprintf(stderr, "bad model\n"); return 1; }
  LiteLT m(c);
  if (!WeightIO::load(m, model)) { fprintf(stderr, "load fail\n"); return 1; }
  printf("loaded, params=%zu\n", m.params());

  // 输入：空格分隔的 id
  // 原来的写法把 const char** 强转成 char** 交给 strtol，并在结尾 ++p：
  // 数字位于串尾时 p 已指向 '\0'，再自增就越界读一个字节。
  Ids src(1, (int)c.max_len);
  int t = 0;
  const char* p = input;
  while (*p && t < c.max_len) {
    while (*p == ' ') ++p;
    if (!*p) break;
    char* end = nullptr;
    long v = strtol(p, &end, 10);
    if (end == p) break;                 // 不是数字，停止解析
    if (v < 0) v = 0;
    if (v >= c.vocab) v = c.vocab - 1;   // 越界 id 会读穿词向量表
    src.at(0, t++) = (int)v;
    p = end;
  }
  const int nTok = t;                 // 必须在 PAD 填充前保存真实 token 数
  for (; t < c.max_len; ++t) src.at(0, t) = TOK_PAD;

  Inferer inf(m);
  inf.begin(src);
  // NAR 的序列长度必须给定：训练时用 PAD 填充，推理若给超长长度就是分布外，
  // 默认按输入 token 数 +1（最后一位应为 EOS）
  if (narLen <= 0) narLen = (nTok > 0 ? nTok + 1 : 8);
  std::vector<int> out = nar ? inf.generate_nar(narLen, c.nar_rounds)
                             : inf.generate_ar(c.max_len);
  printf("%s output ids:", nar ? "NAR" : "AR");
  for (int id : out) if (id > TOK_MASK) printf(" %d", id);
  if (nar) printf("  (len=%d, last=%d%s)", (int)out.size(),
                  out.empty() ? -1 : out.back(),
                  (!out.empty() && out.back() == TOK_EOS) ? ", EOS ok" : ", no EOS");
  printf("\n");
  return 0;
}
