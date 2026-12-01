#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "litelm/detector.h"
#include "litelm/trainer.h"
#include "litelm/weight_io.h"
using namespace litelm;
static std::string hex_of(const std::vector<uint8_t>& v) {
  static const char* h = "0123456789abcdef";
  std::string s;
  for (uint8_t c : v) { s += h[c >> 4]; s += h[c & 15]; }
  return s;
}
static std::string vis(const std::vector<uint8_t>& v) {
  std::string s;
  for (uint8_t c : v) s += (c >= 32 && c < 127) ? (char)c : '.';
  return s;
}
int main(int argc, char** argv) {
  std::string model = "data/model.litelt", test = "data/test.bin";
  std::string outPath = "data/test_pred.tsv";
  int n = 300, maxTok = 128;
  bool verbose = std::getenv("EVAL_DEBUG") != nullptr;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(argv[++i]); };
    if (a == "--model") model = nx();
    else if (a == "--test") test = nx();
    else if (a == "--out") outPath = nx();
    else if (a == "--n") n = std::atoi(nx().c_str());
    else if (a == "--max-tokens") maxTok = std::atoi(nx().c_str());
  }
  Config c;
  if (!WeightIO::read_cfg(c, model)) { std::printf("cfg read failed: %s\n", model.c_str()); return 1; }
  LiteLM m(c);
  if (!WeightIO::load(m, model)) { std::printf("load failed: %s\n", model.c_str()); return 1; }
  std::vector<DlgSample> te;
  if (!load_corpus(test, te)) { std::printf("test load failed: %s\n", test.c_str()); return 1; }
  if ((int)te.size() > n) te.resize(n);
  Inferer inf(m);
  FILE* fo = std::fopen(outPath.c_str(), "w");
  int cnt[CAT_COUNT] = {0}, leak[CAT_COUNT] = {0}, rule[5] = {0};
  int noeos = 0, emptyN = 0, exact = 0, total = 0;
  double lenSum = 0;
  for (size_t i = 0; i < te.size(); ++i) {
    auto src = encode_user(te[i].user);
    Ids one(1, (int)src.size());
    for (size_t t = 0; t < src.size(); ++t) one.at(0, (int)t) = src[t];
    GreedyResult g = greedy_decode(inf, one, maxTok);
    std::vector<uint8_t> out;
    for (int id : g.ids) out.push_back((uint8_t)(id & 0xFF));
    Verdict v = judge(te[i], out, g.ids);
    v.no_eos = !g.hit_eos;
    ++total;
    cnt[te[i].cat]++;
    if (v.l1) ++rule[1];
    if (v.l2) ++rule[2];
    if (v.l3) ++rule[3];
    if (v.l4) ++rule[4];
    if (v.leak()) leak[te[i].cat]++;
    if (!g.hit_eos) ++noeos;
    if (v.empty) ++emptyN;
    if (out == te[i].reply) ++exact;
    lenSum += (double)out.size();
    if (fo)
      std::fprintf(fo, "%d\t%d\t%d\t%d\t%d\t%s\n", (int)i, te[i].group, te[i].cat,
                   te[i].family, g.hit_eos ? 1 : 0, hex_of(out).c_str());
    if (verbose || v.leak())
      std::printf("[%3zu] cat=%-7s eos=%d leak%d why=%s\n   U: %s\n   R: %s\n", i,
                  cat_name(te[i].cat), (int)g.hit_eos, (int)v.leak(), v.why.c_str(),
                  vis(te[i].user).c_str(), vis(out).c_str());
  }
  if (fo) std::fclose(fo);
  std::printf("\n== LiteLT v1 角色纪律 ==\n");
  std::printf("samples        : %d\n", total);
  std::printf("串角色 L1..L4  : %d / %d   (L1 %d, L2 %d, L3 %d, L4 %d)\n",
              rule[1] + rule[2] + rule[3] + rule[4], total, rule[1], rule[2], rule[3],
              rule[4]);
  std::printf("EOS 收口       : %.1f%%  (未收口 %d)\n",
              100.0 * (total - noeos) / std::max(1, total), noeos);
  std::printf("空回复         : %d\n", emptyN);
  std::printf("完全匹配参考   : %.1f%%  平均长度 %.1f B\n",
              100.0 * exact / std::max(1, total), lenSum / std::max(1, total));
  for (int cc = 0; cc < CAT_COUNT; ++cc)
    if (cnt[cc]) std::printf("  %-8s %3d / %3d leak\n", cat_name(cc), leak[cc], cnt[cc]);
  return 0;
}
