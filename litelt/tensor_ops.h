// litelt/tensor_ops.h
#pragma once
#include "config.h"
#include <cmath>

namespace litelt {

template <typename S>
void gelu_forward(const MatS<S>& x, MatS<S>& y) {
    y.resizeLike(x);
    constexpr S c = S(0.7978845608028654);
    for (int r = 0; r < x.rows(); ++r)
        for (int cc = 0; cc < x.cols(); ++cc) {
            S v = x(r, cc);
            y(r, cc) = S(0.5) * v * (S(1.0) + std::tanh(c * (v + S(0.044715) * v * v * v)));
        }
}

template <typename S>
void gelu_backward(const MatS<S>& x, const MatS<S>& dy, MatS<S>& dx) {
    dx.resizeLike(x);
    constexpr S c = S(0.7978845608028654);
    constexpr S k3 = S(0.134145);
    for (int r = 0; r < x.rows(); ++r)
        for (int cc = 0; cc < x.cols(); ++cc) {
            S v = x(r, cc);
            S t = std::tanh(c * (v + S(0.044715) * v * v * v));
            dx(r, cc) = dy(r, cc) * (S(0.5) * (S(1.0) + t)
                        + S(0.5) * v * (S(1.0) - t * t) * c * (S(1.0) + k3 * v * v));
        }
}

// mask=1 有效。loss 与 dlogits 口径一致（均已除有效 token 数）。
template <typename S>
S cross_entropy(const MatS<S>& logits, const IVec& targets, const IVec& mask,
                MatS<S>& dlogits) {
    const int N = logits.rows(), V = logits.cols();
    dlogits.resize(N, V);
    S loss = S(0); int valid = 0;
    for (int i = 0; i < N; ++i) {
        if (mask(i) == 0) { dlogits.row(i).setZero(); continue; }
        ++valid;
        S mx = logits.row(i).maxCoeff();
        S sum = S(0);
        for (int j = 0; j < V; ++j) sum += std::exp(logits(i, j) - mx);
        loss += -(logits(i, targets(i)) - mx - std::log(sum));
        for (int j = 0; j < V; ++j) dlogits(i, j) = std::exp(logits(i, j) - mx) / sum;
        dlogits(i, targets(i)) -= S(1.0);
    }
    if (valid == 0) return S(0);
    loss /= S(valid); dlogits /= S(valid);
    return loss;
}

}
