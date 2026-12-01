#include "litelm/tensor.h"
namespace litelm {
void fill_normal(std::vector<float>& v, float std, RNG& rng) {
  for (auto& x : v) x = rng.normal() * std;
}
}  // namespace litelm
