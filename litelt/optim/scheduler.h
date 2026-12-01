// litelt/optim/scheduler.h
#pragma once
#include <cmath>

namespace litelt {

// warmup 线性升温 + cosine decay 至 min_lr
class LRScheduler {
public:
    LRScheduler(long total, long warmup, float peak, float min_lr)
        : total_(total), warmup_(warmup), peak_(peak), min_lr_(min_lr) {}

    float at(long step) const {
        if (warmup_ > 0 && step <= warmup_) return peak_ * float(step) / float(warmup_);
        float p = float(step - warmup_) / float(std::max(1L, total_ - warmup_));
        if (p > 1.0f) p = 1.0f;
        return min_lr_ + 0.5f * (peak_ - min_lr_) * (1.0f + std::cos(3.14159265f * p));
    }

private:
    long total_, warmup_; float peak_, min_lr_;
};

}
