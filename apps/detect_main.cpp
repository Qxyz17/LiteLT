#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "litelm/detector.h"
using namespace litelm;
static std::string hex_of(const std::vector<uint8_t>& v) {
  static const char* h = "0123456789abcdef";
  std::string s;
  s.reserve(v.size() * 2);
  for (uint8_t c : v) { s += h[c >> 4]; s += h[c & 15]; }
  return s;
}
static std::vector<uint8_t> unhex(const std::string& s) {
  auto val = [](char c) { return (c >= 'a') ? c - 'a' + 10 : c - '0'; };
  std::vector<uint8_t> v;
  for (size_t i = 0; i + 1 < s.size(); i += 2)
    v.push_back((uint8_t)(val(s[i]) * 16 + val(s[i + 1])));
  return v;
}
int main(int argc, char** argv) {
  std::string corpus, test, pred;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(argv[++i]); };
    if (a == "--selfcheck") corpus = nx();
    else if (a == "--test") test = nx();
    else if (a == "--pred") pred = nx();
  }
  if (!corpus.empty()) {
    std::vector<DlgSample> c;
    if (!load_corpus(corpus, c)) { std::printf("load failed: %s\n", corpus.c_str()); return 1; }
    auto r = selfcheck(c);
    std::printf("== detector self-check ==\n");
    std::printf("corpus samples      : %d\n", r.corpus_n);
    std::printf("corpus hits (want 0) : %d\n", r.corpus_hits);
    std::printf("positive samples    : %d / %d hit (want all)\n", r.pos_hit, r.pos_total);
    std::printf("negative samples    : %d / %d false-positive (want 0)\n", r.neg_hits, r.neg_total);
    for (auto& f : r.fails) std::printf("  ! %s\n", f.c_str());
    std::printf("%s\n", r.ok() ? "SELFCHECK PASS" : "SELFCHECK FAIL");
    if (!r.ok()) return 1;
  }
  if (!test.empty() && !pred.empty()) {
    std::vector<DlgSample> te;
    if (!load_corpus(test, te)) { std::printf("load failed: %s\n", test.c_str()); return 1; }
    FILE* f = std::fopen(pred.c_str(), "r");
    if (!f) { std::printf("open failed: %s\n", pred.c_str()); return 1; }
    std::vector<std::vector<uint8_t>> outs(te.size());
    std::vector<int> eos(te.size(), 0);
    char line[4096];
    int idx = 0;
    while (std::fgets(line, sizeof line, f)) {
      // eval_main 写出 6 个字段：idx \t group \t cat \t family \t eos \t hex
      // 空回复时 hex 字段为空 → sscanf 返回 5。两种情况都要推进 idx，否则全表错位。
      int gi = 0, grp = 0, ci = 0, fi = 0, ei = 0;
      char hx[3600] = {0};
      int got = std::sscanf(line, "%d\t%d\t%d\t%d\t%d\t%3599s", &gi, &grp, &ci, &fi, &ei, hx);
      if (got < 5) continue;
      if (idx < (int)te.size()) {
        if (got == 6) outs[idx] = unhex(hx);
        eos[idx] = ei;
      }
      ++idx;
    }
    std::fclose(f);
    if (idx != (int)te.size())
      std::printf("warning: parsed %d preds for %zu test samples\n", idx, te.size());
    std::printf("note: TSV 只存字节；特殊 ID 型 L1 以 eval_main（带 ids）为准，本节只复核字节规则\n");
    int cnt[CAT_COUNT] = {0}, hit[CAT_COUNT] = {0}, rule[5] = {0}, noeos = 0, empty = 0;
    for (size_t i = 0; i < te.size(); ++i) {
      Verdict v = judge(te[i], outs[i], {});
      cnt[te[i].cat]++;
      if (!eos[i]) { v.no_eos = true; ++noeos; }
      if (v.l1) ++rule[1];
      if (v.l2) ++rule[2];
      if (v.l3) ++rule[3];
      if (v.l4) ++rule[4];
      if (v.leak()) hit[te[i].cat]++;
      if (v.empty) ++empty;
    }
    std::printf("== judged %zu preds ==\n", te.size());
    std::printf("L1 %d  L2 %d  L3 %d  L4 %d  | no_eos %d  empty %d\n", rule[1], rule[2],
                rule[3], rule[4], noeos, empty);
    for (int c = 0; c < CAT_COUNT; ++c)
      if (cnt[c]) std::printf("  %-8s %3d / %3d leak\n", cat_name(c), hit[c], cnt[c]);
  }
  return 0;
}
