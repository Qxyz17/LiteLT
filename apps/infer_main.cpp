#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "litelt/model.h"
#include "litelt/weight_io.h"
#include "litelt/infer.h"
using namespace litelt;
int main(int argc, char** argv) {
  const char* model = "data/model.litelt";
  const char* input = "5 7 9 11";
  bool nar = false;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--model")) model = argv[++i];
    else if (!strcmp(argv[i], "--input")) input = argv[++i];
    else if (!strcmp(argv[i], "--nar")) nar = true;
  }
  Config c;
  if (!WeightIO::read_cfg(c, model)) { fprintf(stderr, "bad model\n"); return 1; }
  LiteLT m(c);
  if (!WeightIO::load(m, model)) { fprintf(stderr, "load fail\n"); return 1; }
  printf("loaded, params=%zu\n", m.params());
  // 输入：空格分隔的 id
  Ids src(1, (int)c.max_len);
  int t = 0;
  const char* p = input;
  while (*p && t < c.max_len) {
    if (*p == ' ' || *p == ',') { ++p; continue; }
    char* end = nullptr;
    long v = std::strtol(p, &end, 10);
    if (end == p) break;          // 非数字字符，停止解析
    src.at(0, t++) = (int)v;
    p = end;
  }
  int nIn = t;
  for (; t < c.max_len; ++t) src.at(0, t) = TOK_PAD;
  Inferer inf(m);
  inf.begin(src);
  // NAR 按输入长度 +1 生成（末位是 EOS），AR 生成到 EOS 或长度上限
  std::vector<int> out = nar ? inf.generate_nar(nIn + 1, c.nar_rounds)
                             : inf.generate_ar(c.max_len);
  printf("%s output ids:", nar ? "NAR" : "AR");
  for (int id : out) {
    if (id <= TOK_MASK) continue;
    printf(" %d", id);
  }
  printf("   (in:%d)\n", nIn);
  return 0;
}
