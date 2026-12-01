// 中途 eval / 终验收用的四数字诊断工具（接手文档第 6 节）。
// 训练日志给 loss；本工具给另外三个：
//   ① 贪心输出种类：N 条测试输入里，贪心输出完全不同的条数
//   ② 输出骨架种类：骨架 = 输出前 12 字节（去首尾空白），用于「不同输入→不同输出骨架」
//   ③ 首 token logit 跨输入差：对每个词表坐标取所有输入的首 token logit 的 max-min，
//      再对所有坐标取最大（= max_v max_ij |l_i[v]-l_j[v]|），基线 0.74、门槛 ≥2.2
// 另外打印每条输入的 user / 贪心输出，供第 6 节 C 项「10 条人工看」。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "litelm/detector.h"
#include "litelm/infer.h"
#include "litelm/trainer.h"
#include "litelm/weight_io.h"
using namespace litelm;
static std::string vis(const std::vector<uint8_t>& v) {
  std::string s;
  for (uint8_t c : v) s += (c >= 32 && c < 127) ? (char)c : '.';
  return s;
}
static std::vector<uint8_t> skeleton(const std::vector<uint8_t>& v) {
  size_t b = 0, e = v.size();
  while (b < e && (v[b] == ' ' || v[b] == '\n')) ++b;
  while (e > b && (v[e - 1] == ' ' || v[e - 1] == '\n')) --e;
  size_t n = std::min<size_t>(12, e - b);
  return std::vector<uint8_t>(v.begin() + b, v.begin() + b + n);
}
int main(int argc, char** argv) {
  std::string model = "data/model.litelt", test = "data/test.bin";
  std::string outPath;
  int n = 50, maxTok = 128;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(argv[++i]); };
    if (a == "--model") model = nx();
    else if (a == "--test") test = nx();
    else if (a == "--n") n = std::atoi(nx().c_str());
    else if (a == "--max-tokens") maxTok = std::atoi(nx().c_str());
    else if (a == "--out") outPath = nx();
    else { std::printf("unknown arg: %s\n", a.c_str()); return 2; }
  }
  Config c;
  if (!WeightIO::read_cfg(c, model)) { std::printf("cfg read failed: %s\n", model.c_str()); return 1; }
  LiteLM m(c);
  if (!WeightIO::load(m, model)) { std::printf("load failed: %s\n", model.c_str()); return 1; }
  std::vector<DlgSample> te;
  if (!load_corpus(test, te)) { std::printf("test load failed: %s\n", test.c_str()); return 1; }
  if ((int)te.size() > n) te.resize(n);
  const int V = c.vocab;
  int total = (int)te.size();
  std::vector<std::vector<float>> L0((size_t)total, std::vector<float>(V));
  std::vector<std::vector<uint8_t>> outs((size_t)total);
  std::vector<int> hitEos((size_t)total, 0);
  double lenSum = 0;
  for (int i = 0; i < total; ++i) {
    auto src = encode_user(te[i].user);
    Ids one(1, (int)src.size());
    for (size_t t = 0; t < src.size(); ++t) one.at(0, (int)t) = (int)src[t];
    Inferer inf(m);
    inf.begin(one);
    int limit = std::min(maxTok, inf.max_len() - 1);
    const float* lg = inf.step(0, TOK_ASST);          // 首 token logits
    std::memcpy(L0[i].data(), lg, (size_t)V * sizeof(float));
    int tok = 0;
    for (int v = 1; v < V; ++v) if (lg[v] > lg[tok]) tok = v;
    std::vector<int> ids;
    for (int t = 0; t <= limit; ++t) {
      if (t > 0) {
        lg = inf.step(t, tok);
        tok = 0;
        for (int v = 1; v < V; ++v) if (lg[v] > lg[tok]) tok = v;
      }
      if (tok == TOK_EOS) { hitEos[i] = 1; break; }
      ids.push_back(tok);
    }
    for (int id : ids) outs[i].push_back((uint8_t)(id & 0xFF));
    lenSum += (double)ids.size();
  }
  // ① 输出种类 ② 骨架种类 ③ 首 token logit 跨输入差
  std::vector<std::string> uniqOut, uniqSkel;
  for (int i = 0; i < total; ++i) {
    uniqOut.push_back(std::string((const char*)outs[i].data(), outs[i].size()));
    auto sk = skeleton(outs[i]);
    uniqSkel.push_back(std::string((const char*)sk.data(), sk.size()));
  }
  auto countUniq = [](std::vector<std::string> v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return (int)v.size();
  };
  int dOut = countUniq(uniqOut), dSkel = countUniq(uniqSkel);
  double crossMax = 0.0, crossSum = 0.0;
  int crossN = 0;
  if (total > 1) {
    for (int v = 0; v < V; ++v) {
      float mx = L0[0][v], mn = L0[0][v];
      for (int i = 1; i < total; ++i) {
        mx = std::max(mx, L0[i][v]);
        mn = std::min(mn, L0[i][v]);
      }
      double d = (double)mx - (double)mn;
      crossMax = std::max(crossMax, d);
      crossSum += d;
      ++crossN;
    }
  }
  int noEos = 0;
  for (int i = 0; i < total; ++i) if (!hitEos[i]) ++noEos;
  std::printf("== mid-eval diag (n=%d, maxTokens=%d) ==\n", total, maxTok);
  std::printf("outputs_distinct   : %d / %d\n", dOut, total);
  std::printf("skeleton_distinct  : %d / %d\n", dSkel, total);
  std::printf("logit0_cross_max   : %.3f   (baseline 0.74, gate >=2.2)\n", crossMax);
  std::printf("logit0_cross_mean  : %.3f\n", crossN ? crossSum / crossN : 0.0);
  std::printf("eos_closed         : %.1f%%  (no_eos %d)\n",
              100.0 * (total - noEos) / std::max(1, total), noEos);
  std::printf("avg_out_len        : %.1f B\n", lenSum / std::max(1, total));
  FILE* fo = outPath.empty() ? nullptr : std::fopen(outPath.c_str(), "w");
  for (int i = 0; i < total; ++i) {
    std::printf("[%2d] U: %-58s\n     R: %s\n", i, vis(te[i].user).c_str(),
                vis(outs[i]).c_str());
    if (fo)
      std::fprintf(fo, "%d\t%s\t%s\n", i, vis(te[i].user).c_str(),
                   vis(outs[i]).c_str());
  }
  if (fo) std::fclose(fo);
  return 0;
}
