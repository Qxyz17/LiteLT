#include "litelt/tensor.h"

namespace litelt {

void fill_normal(std::vector<float>& v, float std, RNG& rng) {
  for (auto& x : v) x = rng.normal() * std;
}

}  // namespace litelt
