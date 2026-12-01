// gemm 等价性 + 计时：默认的 4 行分块实现必须与交付包里的旧实现逐位一致，
// 否则「只改访存、不改算术」的说法不成立，冒烟 loss 曲线也不能拿来当等价证据。
// 旧实现（ref_*）= 交付包 ops.cpp 的原始代码（AVX2/FMA 主循环 + 标量尾 + OMP dynamic），
// 在这里原样复刻，只用于对照，不参与训练。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include "litelm/ops.h"
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace litelm;
static double now_s() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}
// ---------------- 旧实现（交付包原始代码） ----------------
static void ref_sgemm(const float* A, const float* B, float* C, int M, int K, int N) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
  for (int i = 0; i < M; ++i) {
    const float* a = A + (size_t)i * K;
    float* c = C + (size_t)i * N;
    for (int k = 0; k < K; ++k) {
      const float* b = B + (size_t)k * N;
      const float av = a[k];
#if defined(__AVX2__)
      __m256 va = _mm256_set1_ps(av);
      int j = 0;
      for (; j + 8 <= N; j += 8)
        _mm256_storeu_ps(c + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(b + j),
                                               _mm256_loadu_ps(c + j)));
      for (; j < N; ++j) c[j] += av * b[j];
#else
      for (int j = 0; j < N; ++j) c[j] += av * b[j];
#endif
    }
  }
}
static void ref_sgemm_bt(const float* A, const float* B, float* C, int M, int K, int N) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j)
      C[(size_t)i * N + j] += dotf(A + (size_t)i * K, B + (size_t)j * K, K);
}
static void ref_sgemm_tt(const float* A, const float* B, float* C, int N, int M, int K) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
  for (int m = 0; m < M; ++m) {
    float* c = C + (size_t)m * K;
    for (int n = 0; n < N; ++n) {
      const float av = A[(size_t)n * M + m];
      if (av == 0.f) continue;
      const float* b = B + (size_t)n * K;
#if defined(__AVX2__)
      __m256 va = _mm256_set1_ps(av);
      int k = 0;
      for (; k + 8 <= K; k += 8)
        _mm256_storeu_ps(c + k, _mm256_fmadd_ps(va, _mm256_loadu_ps(b + k),
                                               _mm256_loadu_ps(c + k)));
      for (; k < K; ++k) c[k] += av * b[k];
#else
      for (int k = 0; k < K; ++k) c[k] += av * b[k];
#endif
    }
  }
}
struct Shape { int M, K, N; const char* name; };
static const int kReps = 5;
// 计时：返回最小耗时（秒）
template <typename F>
static double time_min(F f) {
  double best = 1e30;
  for (int r = 0; r < kReps; ++r) {
    double t0 = now_s();
    f();
    best = std::min(best, now_s() - t0);
  }
  return best;
}
int main() {
  int fail = 0;
#ifdef _OPENMP
  std::printf("OMP threads = %d\n", omp_get_max_threads());
#else
  std::printf("OMP absent\n");
#endif
  std::printf("== sgemm  (C[M,N] += A[M,K]*B[K,N]) ==\n");
  std::printf("%-22s %10s %10s %10s %8s\n", "shape", "ref(ms)", "new(ms)", "speedup", "bitwise");
  std::vector<Shape> gemmShapes = {
      {200, 384, 384, "enc proj"},   {65, 384, 384, "dec self"},
      {200, 384, 1536, "enc ffn1"},  {65, 384, 1536, "dec ffn1"},
      {200, 1536, 384, "enc ffn2"},  {16, 384, 260, "logits"},
      {65, 384, 260, "logits T=65"}, {1, 384, 384, "infer M=1"},
      {5, 384, 384, "short M=5"},    {203, 384, 384, "enc max"},
  };
  for (auto& sh : gemmShapes) {
    int M = sh.M, K = sh.K, N = sh.N;
    std::vector<float> A((size_t)M * K), B((size_t)K * N), C1((size_t)M * N), C2((size_t)M * N);
    RNG rng(11);
    for (auto& x : A) x = rng.normal();
    for (auto& x : B) x = rng.normal();
    for (auto& x : C1) x = rng.normal();
    C2 = C1;
    ref_sgemm(A.data(), B.data(), C1.data(), M, K, N);
    sgemm(A.data(), B.data(), C2.data(), M, K, N);
    bool same = std::memcmp(C1.data(), C2.data(), C1.size() * 4) == 0;
    if (!same) ++fail;
    double tRef = time_min([&] { ref_sgemm(A.data(), B.data(), C1.data(), M, K, N); });
    double tNew = time_min([&] { sgemm(A.data(), B.data(), C2.data(), M, K, N); });
    std::printf("%-22s %10.2f %10.2f %9.2fx %8s\n", sh.name, tRef * 1e3, tNew * 1e3,
                tNew > 0 ? tRef / tNew : 0.0, same ? "OK" : "DIFF");
  }
  std::printf("== sgemm_bt (C[M,N] += A[M,K]*B[N,K]^T) ==\n");
  std::printf("%-22s %10s %10s %10s %8s\n", "shape", "ref(ms)", "new(ms)", "speedup", "bitwise");
  std::vector<Shape> btShapes = {
      {65, 384, 384, "dec dx T=65"}, {200, 384, 384, "enc dx S=200"},
      {65, 384, 260, "logits grad"}, {203, 384, 48, "attn score"},
  };
  for (auto& sh : btShapes) {
    int M = sh.M, K = sh.K, N = sh.N;
    std::vector<float> A((size_t)M * K), B((size_t)N * K), C1((size_t)M * N), C2((size_t)M * N);
    RNG rng(12);
    for (auto& x : A) x = rng.normal();
    for (auto& x : B) x = rng.normal();
    for (auto& x : C1) x = rng.normal();
    C2 = C1;
    ref_sgemm_bt(A.data(), B.data(), C1.data(), M, K, N);
    sgemm_bt(A.data(), B.data(), C2.data(), M, K, N);
    bool same = std::memcmp(C1.data(), C2.data(), C1.size() * 4) == 0;
    if (!same) ++fail;
    double tRef = time_min([&] { ref_sgemm_bt(A.data(), B.data(), C1.data(), M, K, N); });
    double tNew = time_min([&] { sgemm_bt(A.data(), B.data(), C2.data(), M, K, N); });
    std::printf("%-22s %10.2f %10.2f %9.2fx %8s\n", sh.name, tRef * 1e3, tNew * 1e3,
                tNew > 0 ? tRef / tNew : 0.0, same ? "OK" : "DIFF");
  }
  std::printf("== sgemm_tt (C[M,K] += A[N,M]^T*B[N,K]) ==\n");
  std::printf("%-22s %10s %10s %10s %8s\n", "shape", "ref(ms)", "new(ms)", "speedup", "bitwise");
  std::vector<Shape> ttShapes = {
      {65, 384, 384, "dec dW T=65"}, {200, 384, 384, "enc dW S=200"},
      {200, 32, 48, "phi S"},        {65, 384, 1536, "ffn dW"},
      {203, 384, 384, "enc dW max"},
  };
  for (auto& sh : ttShapes) {
    int N = sh.M, M = sh.K, K = sh.N;   // 头文件顺序：A[N,M]、B[N,K]、C[M,K]
    std::vector<float> A((size_t)N * M), B((size_t)N * K), C1((size_t)M * K), C2((size_t)M * K);
    RNG rng(13);
    for (auto& x : A) x = rng.normal();
    for (auto& x : B) x = rng.normal();
    for (auto& x : C1) x = rng.normal();
    C2 = C1;
    ref_sgemm_tt(A.data(), B.data(), C1.data(), N, M, K);
    sgemm_tt(A.data(), B.data(), C2.data(), N, M, K);
    bool same = std::memcmp(C1.data(), C2.data(), C1.size() * 4) == 0;
    if (!same) ++fail;
    double tRef = time_min([&] { ref_sgemm_tt(A.data(), B.data(), C1.data(), N, M, K); });
    double tNew = time_min([&] { sgemm_tt(A.data(), B.data(), C2.data(), N, M, K); });
    std::printf("%-22s %10.2f %10.2f %9.2fx %8s\n", sh.name, tRef * 1e3, tNew * 1e3,
                tNew > 0 ? tRef / tNew : 0.0, same ? "OK" : "DIFF");
  }
  std::printf(fail ? "GEMM EQUIV FAIL (%d)\n" : "GEMM EQUIV PASS\n", fail);
  return fail ? 1 : 0;
}
