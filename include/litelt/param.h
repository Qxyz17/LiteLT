#pragma once
#include <memory>

#include "tensor.h"

namespace litelt {

struct Param {
  std::string name;
  Tensor w;                 // 权重
  Tensor g;                 // 梯度
  Tensor m, v;               // AdamW 状态

  Param(std::string n, Tensor init)
      : name(std::move(n)), w(std::move(init)) {
    g = w.like(); m = w.like(); v = w.like();
  }
  size_t numel() const { return w.numel(); }
};

struct ParamRegistry {
  std::vector<std::unique_ptr<Param>> ps;

  Param* add(const std::string& name, int r, int c) {
    ps.push_back(std::make_unique<Param>(name, Tensor(1, r, c)));
    return ps.back().get();
  }
  Param* add_vec(const std::string& name, int n) { return add(name, 1, n); }

  size_t numel() const {
    size_t n = 0;
    for (auto& p : ps) n += p->numel();
    return n;
  }
  void zero_grad() {
    for (auto& p : ps) p->g.zero();
  }
  Param* find(const std::string& name) {
    for (auto& p : ps) if (p->name == name) return p.get();
    return nullptr;
  }
};

}  // namespace litelt
