#include <chrono>
#include <cstdio>
#include <vector>

#include "litelt/infer.h"
#include "litelt/model.h"
#include "litelt/weight_io.h"

using namespace litelt;
using clk = std::chrono::high_resolution_clock;

int main(int argc, char** argv) {
  const char* model = argc > 1 ? argv[1] : "data/model.litelt";
  Config c;
  if (!WeightIO::read_cfg(c, model)) return 1;
  LiteLT m(c);
  WeightIO::load(m, model);
  Ids src(1, c.max_len);
  RNG rng(9);
  for (int t = 0; t + 1 < c.max_len; ++t) src.at(0, t) = rng.randint(5, 59);
  src.at(0, c.max_len - 1) = TOK_PAD;
  Inferer inf(m);
  inf.begin(src);
  auto t0 = clk::now();
  auto out = inf.generate_ar(c.max_len);
  auto t1 = clk::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  printf("AR decode: %zu tokens in %.3fs -> %.1f tok/s (batch=1, CPU)\n",
         out.size(), sec, out.size() / sec);
  return 0;
}
