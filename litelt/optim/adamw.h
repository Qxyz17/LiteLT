// litelt/optim/adamw.h
#pragma once
#include "../param_registry.h"
#include <cmath>

namespace litelt {

// 解耦 wd：直接作用于 value，不进动量。exclude_wd 跳过 LN/embedding/pos
template <typename S>
class AdamW {
public:
    explicit AdamW(S lr = S(3e-4), S b1 = S(0.9), S b2 = S(0.999),
                   S eps = S(1e-8), S wd = S(0.01))
        : lr_(lr), b1_(b1), b2_(b2), eps_(eps), wd_(wd) {}

    void step(ParamRegistry<S>& reg) {
        ++step_;
        S bc1 = S(1) - std::pow(b1_, S(step_));
        S bc2 = S(1) - std::pow(b2_, S(step_));
        for (auto& kv : reg.all()) {
            auto& ref = kv.second;
            if (!ref.exclude_wd)
                (*ref.value).array() -= lr_ * wd_ * (*ref.value).array();
            (*ref.m).array() = b1_ * (*ref.m).array() + (S(1) - b1_) * (*ref.grad).array();
            (*ref.v).array() = b2_ * (*ref.v).array() + (S(1) - b2_) * (*ref.grad).array().square();
            (*ref.value).array() -= lr_ * ((*ref.m).array() / bc1)
                                  / (((*ref.v).array() / bc2).sqrt() + eps_);
        }
    }

    void set_lr(S lr) { lr_ = lr; }
    S lr() const { return lr_; }
    long step_count() const { return step_; }

private:
    S lr_, b1_, b2_, eps_, wd_;
    long step_ = 0;
};

// 全局 L2 范数裁剪，返回裁剪前范数
template <typename S>
S clip_grad_global(ParamRegistry<S>& reg, S max_norm) {
    S total = S(0);
    for (auto& kv : reg.all())
        total += (*kv.second.grad).array().square().sum();
    S norm = std::sqrt(total);
    if (norm > max_norm && norm > S(0)) {
        S s = max_norm / norm;
        for (auto& kv : reg.all())
            (*kv.second.grad).array() *= s;
    }
    return norm;
}

template <typename S>
bool grads_finite(ParamRegistry<S>& reg) {
    for (auto& kv : reg.all()) {
        const auto& g = *kv.second.grad;
        for (int i = 0; i < g.size(); ++i)
            if (!std::isfinite(g.data()[i])) return false;
    }
    return true;
}

}
