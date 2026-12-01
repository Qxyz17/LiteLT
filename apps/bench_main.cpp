#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "litelm/infer.h"
#include "litelm/trainer.h"
#include "litelm/weight_io.h"
using namespace litelm;
int main(int argc, char** argv) {
  std::string path = argv[1] ? argv[1] : "data/model.litelt";
  int runs = argc > 2 ? std::atoi(argv[2]) : 3;
  Config c;
  if (!WeightIO::read_cfg(c, path)) { std::printf("cfg read failed\n"); return 1; }
  LiteLM m(c);
  if (!WeightIO::load(m, path)) { std::printf("load failed\n"); return 1; }
  std::vector<uint8_t> u;
  for (const char* p = "Hello, could you help me set up the router in the Berlin office?";
       *p; ++p) u.push_back((uint8_t)*p);
  auto src = encode_user(u);
  Ids one(1, (int)src.size());
  for (size_t t = 0; t < src.size(); ++t) one.at(0, (int)t) = src[t];
  for (int r = 0; r < runs; ++r) {
    Inferer inf(m);
    auto t0 = std::chrono::steady_clock::now();
    GreedyResult g = greedy_decode(inf, one, 64);
    auto t1 = std::chrono::steady_clock::now();
    double s = std::chrono::duration<double>(t1 - t0).count();
    std::printf("AR decode: %zu tokens in %.3fs -> %.1f tok/s (batch=1, CPU)\n",
                g.ids.size() + 1, s, (g.ids.size() + 1) / s);
  }
  std::printf("params=%zu\n", m.params());
  return 0;
}
