// litelt/layers/linear.h
#pragma once
#include "../param_registry.h"
#include "../rng.h"

namespace litelt {

template <typename S>
class Linear : public Layer<S> {
public:
    using Mat = MatS<S>;
    Mat W, dW, mW, vW;
    Mat b, db, mb, vb;
    bool has_bias;

    explicit Linear(int in, int out, bool bias = true) : has_bias(bias) {
        std::normal_distribution<S> dist(S(0), std::sqrt(S(2.0) / S(in)));
        auto& rng = global_rng().get("init");
        W.resize(in, out);
        for (int i = 0; i < W.size(); ++i) W.data()[i] = dist(rng);
        dW = Mat::Zero(in, out); mW = Mat::Zero(in, out); vW = Mat::Zero(in, out);
        if (has_bias) {
            b = Mat::Zero(1, out); db = Mat::Zero(1, out);
            mb = Mat::Zero(1, out); vb = Mat::Zero(1, out);
        }
    }

    Mat forward(const Mat& x) {
        x_cache = x;
        Mat y = x * W;
        if (has_bias) y.rowwise() += b.row(0);
        return y;
    }

    Mat backward(const Mat& dy) {
        dW.noalias() += x_cache.transpose() * dy;
        if (has_bias) db.noalias() += dy.colwise().sum();
        return dy * W.transpose();
    }

    void attach(ParamRegistry<S>& reg, const std::string& p) override {
        reg.register_param(p + ".W", W, dW, mW, vW);
        if (has_bias) reg.register_param(p + ".b", b, db, mb, vb);
    }

private:
    Mat x_cache;
};

}
