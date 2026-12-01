#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "litelm/infer.h"
#include "litelm/trainer.h"
#include "litelm/weight_io.h"
using namespace litelm;
int main(int argc, char** argv) {
  std::string model = "data/model.litelt", input;
  int maxTok = 128;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(argv[++i]); };
    if (a == "--model") model = nx();
    else if (a == "--input") input = nx();
    else if (a == "--max-tokens") maxTok = std::atoi(nx().c_str());
  }
  if (input.empty()) { std::printf("usage: infer_main --model M --input \"text\"\n"); return 1; }
  Config c;
  if (!WeightIO::read_cfg(c, model)) { std::printf("cfg read failed\n"); return 1; }
  LiteLM m(c);
  if (!WeightIO::load(m, model)) { std::printf("load failed\n"); return 1; }
  std::vector<uint8_t> u(input.begin(), input.end());
  auto src = encode_user(u);
  Ids one(1, (int)src.size());
  for (size_t t = 0; t < src.size(); ++t) one.at(0, (int)t) = src[t];
  Inferer inf(m);
  GreedyResult g = greedy_decode(inf, one, maxTok);
  std::printf("assistant> ");
  for (int id : g.ids) std::putchar((id >= 32 && id < 127) ? id : '.');
  std::printf("\n[%zu bytes, eos=%d, in=%zu bytes, params=%zu]\n", g.ids.size(),
              (int)g.hit_eos, u.size(), m.params());
  return 0;
}
