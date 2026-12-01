// litelt/layers/ffn.h
#pragma once
#include "linear.h"
#include "dropout.h"
#include "../tensor_ops.h"

namespace litelt {

template <typename S>
class FFN : public Layer<S> {
public:
    using Mat = MatS<S>;

    FFN(int d, int hidden, float dropout_p = 0.0f)
        : fc1(d, hidden, true), fc2(hidden, d, true), drop_(dropout_p, "ffn.drop") {}

    Mat forward(const Mat& x) {
        x_c = x;
        h_c = fc1.forward(x);
        Mat h_act;
        gelu_forward(h_c, h_act);
        h_act_c = h_act;
        return fc2.forward(drop_.forward(h_act_c));
    }

    Mat backward(const Mat& dy) {
        Mat dh_act = fc2.backward(dy);
        Mat dh;
        gelu_backward(h_c, drop_.backward(dh_act), dh);
        return fc1.backward(dh);
    }

    void attach(ParamRegistry<S>& reg, const std::string& p) override {
        fc1.attach(reg, p + ".fc1"); fc2.attach(reg, p + ".fc2");
    }

protected:
    using Layer<S>::training_;

    void on_mode_changed() override { if (training_) drop_.train(); else drop_.eval(); }

private:
    Linear<S> fc1, fc2;
    Dropout<S> drop_;
    Mat x_c, h_c, h_act_c;
};

}
