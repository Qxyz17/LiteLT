// litelt/layers/embedding.h
#pragma once
#include "../param_registry.h"
#include "../rng.h"

namespace litelt {

// 输入是 IVec 不是 Mat：不能用通用 harness，参数梯度须独立数值校验
template <typename S>
class Embedding : public Layer<S> {
public:
    using Mat = MatS<S>;
    Mat W, dW, mW, vW;

    Embedding(int vocab, int d) {
        std::normal_distribution<S> dist(S(0), S(0.02));
        auto& rng = global_rng().get("init");
        W.resize(vocab, d);
        for (int i = 0; i < W.size(); ++i) W.data()[i] = dist(rng);
        dW = Mat::Zero(vocab, d); mW = Mat::Zero(vocab, d); vW = Mat::Zero(vocab, d);
    }

    Mat forward(const IVec& ids) {
        ids_c = ids;
        Mat out(ids.size(), W.cols());
        for (int i = 0; i < ids.size(); ++i) out.row(i) = W.row(ids(i));
        return out;
    }

    // scatter-add；无输入梯度（ids 离散）
    void backward(const Mat& dy) {
        for (int i = 0; i < dy.rows(); ++i) dW.row(ids_c(i)) += dy.row(i);
    }

    void attach(ParamRegistry<S>& reg, const std::string& p) override {
        reg.register_param(p + ".W", W, dW, mW, vW, true);   // embedding 排除 wd
    }

private:
    IVec ids_c;
};

// 可学习位置编码。超出 max_len 直接越界——调用方负责长度约束
template <typename S>
class PositionalEncoding : public Layer<S> {
public:
    using Mat = MatS<S>;
    Mat P, dP, mP, vP;

    PositionalEncoding(int max_len, int d) {
        std::normal_distribution<S> dist(S(0), S(0.02));
        auto& rng = global_rng().get("init");
        P.resize(max_len, d);
        for (int i = 0; i < P.size(); ++i) P.data()[i] = dist(rng);
        dP = Mat::Zero(max_len, d); mP = Mat::Zero(max_len, d); vP = Mat::Zero(max_len, d);
    }

    Mat forward(const Mat& x) {
        used_ = x.rows();
        return x + P.topRows(x.rows());
    }

    Mat backward(const Mat& dy) {
        dP.topRows(dy.rows()) += dy;
        return dy;
    }

    void attach(ParamRegistry<S>& reg, const std::string& p) override {
        reg.register_param(p + ".P", P, dP, mP, vP, true);
    }

private:
    int used_ = 0;
};

}
