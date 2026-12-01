#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "litelt/infer.h"
#include "litelt/model.h"
#include "litelt/weight_io.h"
using namespace litelt;

// 评测 copy 任务：对数据文件里的样本做贪心解码，统计整句匹配率 / token 准确率
static void run_eval(LiteLT& m, const std::vector<std::vector<int>>& samples,
                     int n, bool nar, int narRounds) {
  int exact = 0, tokOk = 0, tokAll = 0;
  for (int i = 0; i < n; ++i) {
    const std::vector<int>& s = samples[i];
    Ids src(1, m.cfg.max_len);
    for (int t = 0; t < m.cfg.max_len; ++t)
      src.at(0, t) = (t < (int)s.size()) ? s[t] : TOK_PAD;
    Inferer inf(m);
    inf.begin(src);
    std::vector<int> out = nar ? inf.generate_nar((int)s.size() + 1, narRounds)
                               : inf.generate_ar((int)s.size() + 1);
    // 去掉 BOS/EOS/PAD 后逐位比对
    std::vector<int> pred;
    for (int id : out) {
      if (id == TOK_BOS) continue;
      if (id == TOK_EOS || id == TOK_PAD) break;
      pred.push_back(id);
    }
    if (getenv("EVAL_DEBUG") && i < 5) {
      std::printf("  #%d raw:", i);
      for (int id : out) std::printf(" %d", id);
      std::printf("  | pred %zu / tgt %zu\n", pred.size(), s.size());
    }
    bool same = pred.size() == s.size();
    for (size_t t = 0; t < s.size(); ++t) {
      ++tokAll;
      int p = t < pred.size() ? pred[t] : -1;
      if (p == s[t]) ++tokOk;
      else same = false;
    }
    if (same) ++exact;
  }
  std::printf("%s  n=%d  exact=%.1f%%  token_acc=%.1f%%\n", nar ? "NAR" : "AR ", n,
              100.0 * exact / n, 100.0 * tokOk / tokAll);
}

int main(int argc, char** argv) {
  const char* model = "data/model.litelt";
  const char* data = "data/copy.bin";
  int n = 100, rounds = 2;
  bool both = true, nar = false;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--model")) model = argv[++i];
    else if (!strcmp(argv[i], "--data")) data = argv[++i];
    else if (!strcmp(argv[i], "--n")) n = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--nar")) { nar = true; both = false; }
    else if (!strcmp(argv[i], "--ar")) { nar = false; both = false; }
    else if (!strcmp(argv[i], "--rounds")) rounds = atoi(argv[++i]);
  }
  Config c;
  if (!WeightIO::read_cfg(c, model)) { std::fprintf(stderr, "bad model\n"); return 1; }
  LiteLT m(c);
  if (!WeightIO::load(m, model)) { std::fprintf(stderr, "load fail\n"); return 1; }

  FILE* f = fopen(data, "rb");
  if (!f) { std::fprintf(stderr, "no data: %s\n", data); return 1; }
  int total; if (fread(&total, 4, 1, f) != 1) { fclose(f); return 1; }
  std::vector<std::vector<int>> samples(total);
  for (int i = 0; i < total; ++i) {
    int len; if (fread(&len, 4, 1, f) != 1) break;
    samples[i].resize(len);
    if (fread(samples[i].data(), 4, len, f) != (size_t)len) break;
  }
  fclose(f);
  if (n > total) n = total;
  std::printf("model=%s  data=%s (n=%d)\n", model, data, n);
  if (both || !nar) run_eval(m, samples, n, false, rounds);
  if (both || nar) run_eval(m, samples, n, true, rounds);
  return 0;
}
