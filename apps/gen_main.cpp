// apps/gen_main.cpp
// 推理 demo：加载权重，三种生成路径对同一输入输出。
#include "../litelt/layers/model.h"
#include "../litelt/io/weight_io.h"
#include <cstdio>
#include <random>

using namespace litelt;

int main() {
    set_global_seed(2026);
    const int V = 32, D = 32, MAXL = 16, F = 16, HID = 64, WIN = 4;

    // 构造顺序必须与 train_main 完全一致（init 流共享）
    LiteLT<float> model(V, D, MAXL, F, HID, WIN, 1, 1, {0});
    ParamRegistry<float> reg; model.attach(reg, "m");
    if (!WeightIO::load("copytask.litelt", reg, model.extra_tensors())) {
        printf("load failed (run train_main first)\n"); return 1;
    }

    std::mt19937 g(3);
    std::uniform_int_distribution<int> id(5, V - 1);
    IVec src(6);
    for (int i = 0; i < 6; ++i) src(i) = id(g);

    printf("src     :"); for (int i = 0; i < 6; ++i) printf(" %2d", src(i)); printf("\n");

    IVec a = model.generate_ar(src, 1, 2, 10);
    printf("ar      :"); for (int i = 0; i < a.size(); ++i) printf(" %2d", a(i)); printf("\n");

    IVec c = model.generate_ar_cached(src, 1, 2, 10);
    printf("ar-cache:"); for (int i = 0; i < c.size(); ++i) printf(" %2d", c(i)); printf("\n");

    IVec p = model.generate_parallel(src, 1, 2, 3, 8, 3);
    printf("parallel:"); for (int i = 0; i < p.size(); ++i) printf(" %2d", p(i)); printf("\n");

    // 两条 AR 路径输出必须逐 token 一致（同一数学，不同复杂度）
    bool same = a.size() == c.size();
    for (int i = 0; same && i < a.size(); ++i) same = a(i) == c(i);
    printf("ar == ar-cache: %s\n", same ? "yes" : "NO");
    return same ? 0 : 1;
}
