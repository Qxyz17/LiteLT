// litelt/layers/dropout.h
#pragma once
#include "../param_registry.h"
#include "../rng.h"

namespace litelt {

// inverted dropout。forward 非确定，不能直接进 gradcheck 两个 harness。
template <typename S>
class Dropout : public Layer<S> {
public:
    using Mat = MatS<S>;

    Dropout(float p, const std::string& stream) : p_(p), stream_(stream) {}

    Mat forward(const Mat& x) {
        if (!training_ || p_ <= 0.0f) { mask_ = Mat(); return x; }
        mask_ = Mat::Zero(x.rows(), x.cols());
        S keep = S(1.0) / (S(1.0) - S(p_));
        auto& rng = global_rng().get(stream_);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        for (int r = 0; r < x.rows(); ++r)
            for (int c = 0; c < x.cols(); ++c)
                if (u(rng) >= p_) mask_(r, c) = keep;
        return x.cwiseProduct(mask_);
    }

    Mat backward(const Mat& dy) {
        if (!training_ || p_ <= 0.0f) return dy;
        return dy.cwiseProduct(mask_);
    }

    void attach(ParamRegistry<S>&, const std::string&) override {}

protected:
    // 依赖基类 Layer<S> 的名字必须显式引入，否则 /permissive- 下不可见
    using Layer<S>::training_;

private:
    float p_; std::string stream_; Mat mask_;
};

}
