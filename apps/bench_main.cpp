// apps/bench_main.cpp
#include "../litelt/layers/model.h"
#include "../litelt/io/weight_io.h"
#include <chrono>
#include <cstdio>
#include <random>

using namespace litelt;
using clk = std::chrono::steady_clock;

static double ms(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

int main() {
    set_global_seed(2026);
    const int V = 32, D = 64, MAXL = 64, F = 32, HID = 128, WIN = 8;

    LiteLT<float> model(V, D, MAXL, F, HID, WIN, 2, 2, {0});
    ParamRegistry<float> reg; model.attach(reg, "m");
    printf("params      : %lld\n", reg.numel());

    std::mt19937 g(3);
    std::uniform_int_distribution<int> id(5, V - 1);
    IVec src(32);
    for (int i = 0; i < 32; ++i) src(i) = id(g);

    // encode 吞吐
    model.eval();
    auto t0 = clk::now();
    const int REP = 50;
    for (int i = 0; i < REP; ++i) model.encode(src);
    auto t1 = clk::now();
    printf("encode      : %.3f ms/seq\n", ms(t0, t1) / REP);

    // AR 无 cache
    t0 = clk::now();
    for (int i = 0; i < 10; ++i) model.generate_ar(src, 1, 2, 16);
    t1 = clk::now();
    double tok_nc = 10.0 * 16 / (ms(t0, t1) / 1000.0);
    printf("ar (no cache)   : %.1f tokens/s\n", tok_nc);

    // AR 有 cache
    t0 = clk::now();
    for (int i = 0; i < 10; ++i) model.generate_ar_cached(src, 1, 2, 16);
    t1 = clk::now();
    double tok_c = 10.0 * 16 / (ms(t0, t1) / 1000.0);
    printf("ar (kv cache)   : %.1f tokens/s  (speedup %.2fx)\n", tok_c, tok_c / tok_nc);

    // 并行生成
    t0 = clk::now();
    for (int i = 0; i < 10; ++i) model.generate_parallel(src, 1, 2, 3, 16, 3);
    t1 = clk::now();
    printf("parallel gen    : %.1f tokens/s\n", 10.0 * 16 / (ms(t0, t1) / 1000.0));
    return 0;
}
