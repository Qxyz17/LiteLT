// litelt/layers/layernorm.h
#pragma once
#include "../param_registry.h"

namespace litelt {

// 行=token，按特征维归一；有偏方差；backward 两处均值均为特征维均值
template <typename S>
class LayerNorm : public Layer<S> {
public:
    using Mat = MatS<S>; using Col = ColS<S>;
    Mat gamma, beta, dgamma, dbeta, mg, vg, mb, vb;
    S eps_;

    explicit LayerNorm(int d, S eps = S(1e-5)) : eps_(eps) {
        gamma = Mat::Constant(1, d, S(1.0));
        beta = Mat::Zero(1, d);
        dgamma = dbeta = mg = vg = mb = vb = Mat::Zero(1, d);
    }

    Mat forward(const Mat& x) {
        const int N = x.rows();
        Col mean = x.rowwise().mean();
        Mat xc = x - mean.replicate(1, x.cols());
        Col var = xc.array().square().rowwise().mean().matrix();
        rstd_c = (var.array() + eps_).unaryExpr(
            [](S v) { return S(1.0) / std::sqrt(v); }).matrix();
        x_hat_c = xc.cwiseProduct(rstd_c.replicate(1, x.cols()));
        return x_hat_c.cwiseProduct(gamma.replicate(N, 1)) + beta.replicate(N, 1);
    }

    Mat backward(const Mat& dy) {
        dgamma += dy.cwiseProduct(x_hat_c).colwise().sum();
        dbeta  += dy.colwise().sum();
        Mat dy_hat = dy.cwiseProduct(gamma.replicate(dy.rows(), 1));
        Col m1 = dy_hat.rowwise().mean();
        Col m2 = dy_hat.cwiseProduct(x_hat_c).rowwise().mean();
        Mat t = dy_hat - m1.replicate(1, dy.cols());
        t -= x_hat_c.cwiseProduct(m2.replicate(1, dy.cols()));
        return t.cwiseProduct(rstd_c.replicate(1, dy.cols()));
    }

    void attach(ParamRegistry<S>& reg, const std::string& p) override {
        reg.register_param(p + ".gamma", gamma, dgamma, mg, vg, true);
        reg.register_param(p + ".beta",  beta,  dbeta,  mb, vb, true);
    }

private:
    Mat x_hat_c; Col rstd_c;
};

}
