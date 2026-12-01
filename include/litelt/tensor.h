#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace litelt {

// 3-D tensor: batch × rows × cols，行主序，f32。
struct Tensor {
  int b = 0, r = 0, c = 0;
  std::vector<float> d;

  Tensor() = default;
  Tensor(int b_, int r_, int c_)
      : b(b_), r(r_), c(c_), d((size_t)b_ * r_ * c_) {}

  size_t numel() const { return d.size(); }
  float* at(int i) { return d.data() + (size_t)i * r * c; }
  const float* at(int i) const { return d.data() + (size_t)i * r * c; }
  float* row(int i, int j) { return at(i) + (size_t)j * c; }
  const float* row(int i, int j) const { return at(i) + (size_t)j * c; }
  void zero() { std::fill(d.begin(), d.end(), 0.f); }
  Tensor like() const { return Tensor(b, r, c); }
};

// (B,T) int id 矩阵
struct Ids {
  int b = 0, t = 0;
  std::vector<int> v;

  Ids() = default;
  Ids(int b_, int t_) : b(b_), t(t_), v((size_t)b_ * t_) {}
  int& at(int i, int j) { return v[(size_t)i * t + j]; }
  int at(int i, int j) const { return v[(size_t)i * t + j]; }
};

inline void acc(Tensor& dst, const Tensor& src) {  // dst += src
  for (size_t i = 0; i < dst.d.size(); ++i) dst.d[i] += src.d[i];
}

// ---- RNG (splitmix64 + Box-Muller) ----
struct RNG {
  uint64_t s;
  explicit RNG(uint64_t seed = 0x9E3779B97F4A7C15ull) : s(seed) {}

  uint64_t next() {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 31)) * 0x94D049BB133111EBull;
    return z ^ (z >> 32);
  }
  // (next() >> 40) 只有 24 位，必须除以 2^24 才落在 [0,1)；除以 2^20 会得到
  // [0,16)，进而让 normal() 对负数开方得 NaN、randint 溢出词表范围。
  float uniform() { return (float)(next() >> 40) * (1.0f / 16777216.0f); }
  float normal() {
    float u1 = uniform() + 1e-7f, u2 = uniform();
    return std::sqrt(-2.f * std::log(u1)) * std::cos(6.2831853f * u2);
  }
  int randint(int lo, int hi) { return lo + (int)(uniform() * (hi - lo + 1)); }
};

void fill_normal(std::vector<float>& v, float std, RNG& rng);

}  // namespace litelt
