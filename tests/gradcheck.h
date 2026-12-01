// tests/gradcheck.h
#pragma once
#include "../litelt/config.h"
#include "../litelt/param_registry.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace litelt { namespace gradcheck {

template <typename S>
bool relerr(const MatS<S>& a, const MatS<S>& n, double tol, const char* tag,
            bool report = true) {
    double worst = 0.0; int wr = 0, wc = 0;
    int over = 0; double maxabs = 0.0;
    for (int r = 0; r < a.rows(); ++r)
        for (int c = 0; c < a.cols(); ++c) {
            double av = double(a(r, c)), nv = double(n(r, c));
            double den = std::max({std::abs(av), std::abs(nv), 1e-8});
            double e = std::abs(av - nv) / den;
            maxabs = std::max(maxabs, std::abs(av));
            if (e >= tol) ++over;
            if (e > worst) { worst = e; wr = r; wc = c; }
        }
    if (worst >= tol) {
        if (report)
            std::fprintf(stderr,
                         "[gradcheck:%s] FAIL worst rel err %.3e at (%d,%d) analytic=%.3e numeric=%.3e absdiff=%.3e | elems_over_tol=%d/%d max|analytic|=%.3e\n",
                         tag, worst, wr, wc, double(a(wr, wc)), double(n(wr, wc)),
                         std::abs(double(a(wr, wc)) - double(n(wr, wc))),
                         over, int(a.size()), maxabs);
        return false;
    }
    return true;
}

template <typename S>
MatS<S> fixed_probe(int r, int c) {
    MatS<S> m(r, c);
    std::mt19937 g(4242);
    std::normal_distribution<double> d(0, 1);
    for (int i = 0; i < m.size(); ++i) m.data()[i] = S(d(g));
    return m;
}

template <typename S>
S dot(const MatS<S>& a, const MatS<S>& b) { return (a.array() * b.array()).sum(); }

template <typename S, typename F>
bool check_fn(const MatS<S>& x, const MatS<S>& analytic, F f,
              double tol = 1e-4, S eps = S(1e-5), bool report = true) {
    MatS<S> num(x.rows(), x.cols());
    for (int r = 0; r < x.rows(); ++r)
        for (int c = 0; c < x.cols(); ++c) {
            MatS<S> xp = x;
            xp(r, c) += eps;      S lp = f(xp);
            xp(r, c) -= S(2)*eps; S lm = f(xp);
            num(r, c) = (lp - lm) / (S(2) * eps);
        }
    return relerr(analytic, num, tol, "fn", report);
}

// 要求 layer.forward 确定性（含 Dropout 的层不适用）
template <typename S, typename LayerT>
bool check_input_grad(LayerT& layer, const MatS<S>& x,
                      double tol = 1e-4, S eps = S(1e-5)) {
    MatS<S> y = layer.forward(x);
    MatS<S> R = fixed_probe<S>(y.rows(), y.cols());
    MatS<S> dx = layer.backward(R);
    MatS<S> num(x.rows(), x.cols());
    for (int r = 0; r < x.rows(); ++r)
        for (int c = 0; c < x.cols(); ++c) {
            MatS<S> xp = x;
            xp(r, c) += eps;
            S lp = dot(layer.forward(xp), R);
            xp(r, c) -= S(2) * eps;
            S lm = dot(layer.forward(xp), R);
            num(r, c) = (lp - lm) / (S(2) * eps);
        }
    return relerr(dx, num, tol, "input");
}

template <typename S, typename LayerT>
bool check_param_grad(LayerT& layer, ParamRegistry<S>& reg, const MatS<S>& x,
                      double tol = 1e-4, S eps = S(1e-5)) {
    MatS<S> y = layer.forward(x);
    MatS<S> R = fixed_probe<S>(y.rows(), y.cols());
    reg.zero_grad();
    layer.backward(R);

    std::vector<MatS<S>> snap;
    for (auto& kv : reg.all()) snap.push_back(*kv.second.grad);

    bool ok = true; size_t idx = 0;
    for (auto& kv : reg.all()) {
        MatS<S>* val = kv.second.value;
        MatS<S> num = MatS<S>::Zero(val->rows(), val->cols());
        for (int k = 0; k < val->size(); ++k) {
            S orig = val->data()[k];
            val->data()[k] = orig + eps; S lp = dot(layer.forward(x), R);
            val->data()[k] = orig - eps; S lm = dot(layer.forward(x), R);
            val->data()[k] = orig;
            num.data()[k] = (lp - lm) / (S(2) * eps);
        }
        ok &= relerr(snap[idx], num, tol, kv.first.c_str());
        ++idx;
    }
    return ok;
}

}}
