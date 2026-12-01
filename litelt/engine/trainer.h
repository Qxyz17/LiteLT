// litelt/engine/trainer.h
#pragma once
#include "../layers/model.h"
#include "../optim/adamw.h"
#include "../optim/scheduler.h"
#include "../tensor_ops.h"
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace litelt {

struct Sample { IVec src, tgt; };   // tgt 为标签（含 EOS）

class Trainer {
public:
    LiteLT<float>& model_;
    ParamRegistry<float>& reg_;
    AdamW<float>& opt_;
    float clip_norm_ = 1.0f;

    Trainer(LiteLT<float>& m, ParamRegistry<float>& r, AdamW<float>& o)
        : model_(m), reg_(r), opt_(o) {}

    // tgt_in = [BOS, tgt[:-1]]；labels = tgt；同长样本（Demo 数据集定长，
    // 无 padding 路径——pad 的 loss masking 已在 cross_entropy 内实现）
    float train_step(const std::vector<Sample>& batch, int bos) {
        reg_.zero_grad();
        float total = 0; int n = 0;
        for (auto& s : batch) {
            int L = (int)s.tgt.size();
            IVec tgt_in(L);
            tgt_in(0) = bos;
            for (int i = 1; i < L; ++i) tgt_in(i) = s.tgt(i - 1);
            IVec mask = IVec::Ones(L);

            MatS<float> logits = model_.forward_train(s.src, tgt_in);
            MatS<float> dl;
            total += cross_entropy<float>(logits, s.tgt, mask, dl);
            ++n;
            model_.backward_train(dl);
        }
        if (!grads_finite(reg_)) {
            std::fprintf(stderr, "[trainer] NaN/Inf grad detected, step aborted\n");
            std::exit(1);
        }
        clip_grad_global(reg_, clip_norm_);
        opt_.step(reg_);
        return total / std::max(1, n);
    }

    float run(const std::vector<Sample>& data, int epochs, int batch_size,
              int bos, long seed = 0, bool verbose = true) {
        std::mt19937 shuf_rng(seed ? seed : 12345);
        std::vector<size_t> order(data.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;

        float last = 0;
        for (int e = 0; e < epochs; ++e) {
            std::shuffle(order.begin(), order.end(), shuf_rng);
            float epoch_loss = 0; int nb = 0;
            for (size_t i = 0; i < order.size(); i += batch_size) {
                std::vector<Sample> batch;
                for (size_t j = i; j < std::min(order.size(), i + batch_size); ++j)
                    batch.push_back(data[order[j]]);
                epoch_loss += train_step(batch, bos);
                ++nb;
            }
            last = epoch_loss / std::max(1, nb);
            if (verbose && (e % 10 == 0 || e == epochs - 1))
                std::printf("epoch %4d  loss %.4f  ppl %.2f  lr %.2e\n",
                            e, last, std::exp(std::min(20.0f, last)), opt_.lr());
        }
        return last;
    }
};

}
