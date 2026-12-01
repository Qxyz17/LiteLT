// apps/train_main.cpp
// 训练 demo：copy 任务（tgt = src + EOS），训练后保存权重。
#include "../litelt/engine/trainer.h"
#include "../litelt/io/weight_io.h"
#include <random>
#include <cstdio>

using namespace litelt;

int main() {
    set_global_seed(2026);
    const int V = 32, D = 32, MAXL = 16, F = 16, HID = 64, WIN = 4;

    LiteLT<float> model(V, D, MAXL, F, HID, WIN, 1, 1, {0});
    ParamRegistry<float> reg; model.attach(reg, "m");
    printf("params: %lld\n", reg.numel());

    AdamW<float> opt(3e-3f, 0.9f, 0.999f, 1e-8f, 0.0f);
    LRScheduler sched(600, 50, 3e-3f, 3e-4f);
    Trainer tr(model, reg, opt);

    std::mt19937 g(7);
    std::uniform_int_distribution<int> id(5, V - 1);
    std::vector<Sample> data;
    for (int i = 0; i < 128; ++i) {
        IVec src(6), tgt(7);
        for (int j = 0; j < 6; ++j) src(j) = id(g);
        for (int j = 0; j < 6; ++j) tgt(j) = src(j);
        tgt(6) = 2;
        data.push_back({src, tgt});
    }

    const int BOS = 1;
    for (int step = 0; step < 600; ++step) {
        opt.set_lr(sched.at(step));
        float l = tr.train_step(data, BOS);
        if (step % 50 == 0)
            printf("step %4d loss %.4f lr %.2e\n", step, l, opt.lr());
    }

    // 副作用不能放进 assert：Release 定义 NDEBUG 时整个表达式会被丢弃，文件根本不会写
    if (!WeightIO::save("copytask.litelt", reg, model.extra_tensors())) {
        printf("save failed\n");
        return 1;
    }
    printf("saved copytask.litelt\n");
    return 0;
}
