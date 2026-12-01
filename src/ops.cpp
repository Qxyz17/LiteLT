#include "litelt/ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX2__) || defined(_MSC_VER)
#include <immintrin.h>
#endif

namespace litelt {

float dotf(const float* a, const float* b, int n) {
  float r = 0.f;
#if defined(__AVX2__)
  __m256 s = _mm256_setzero_ps();
  int i = 0;
  for (; i + 8 <= n; i += 8)
    s = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s);
  alignas(32) float buf[8];
  _mm256_store_ps(buf, s);
  r = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7];
  for (; i < n; ++i) r += a[i] * b[i];
#else
  for (int i = 0; i < n; ++i) r += a[i] * b[i];
#endif
  return r;
}

// C[M,N] += A[M,K]·B[K,N] —— 按 k 广播、AVX2 FMA 沿 N 推进
void sgemm(const float* A, const float* B, float* C, int M, int K, int N) {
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
      for (; j + 8 <= N; j += 8) {
        _mm256_storeu_ps(c + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(b + j),
                                               _mm256_loadu_ps(c + j)));
      }
      for (; j < N; ++j) c[j] += av * b[j];
#else
      for (int j = 0; j < N; ++j) c[j] += av * b[j];
#endif
    }
  }
}

// C[M,N] += A[M,K]·Bᵀ（B 按 [N,K] 存放）
void sgemm_bt(const float* A, const float* B, float* C, int M, int K, int N) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j)
      C[(size_t)i * N + j] += dotf(A + (size_t)i * K, B + (size_t)j * K, K);
}

// C[M,K] += Aᵀ·B（A:[N,M]、B:[N,K]）
void sgemm_tt(const float* A, const float* B, float* C, int N, int M, int K) {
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

void softmax_row(float* x, int n) {
  float mx = x[0];
  for (int i = 1; i < n; ++i) mx = std::max(mx, x[i]);
  float s = 0.f;
  for (int i = 0; i < n; ++i) { x[i] = std::exp(x[i] - mx); s += x[i]; }
  float inv = 1.f / (s + 1e-12f);
  for (int i = 0; i < n; ++i) x[i] *= inv;
}

void add_row_bias(float* y, const float* bias, int rows, int cols) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int r = 0; r < rows; ++r) {
    float* yrow = y + (size_t)r * cols;
    for (int c = 0; c < cols; ++c) yrow[c] += bias[c];
  }
}

void colsum_into(const float* dy, float* db, int rows, int cols) {
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) db[c] += dy[(size_t)r * cols + c];
}

Tensor split_heads(const Tensor& x, int H) {
  int B = x.b, T = x.r, d = x.c, dh = d / H;
  Tensor out(B * H, T, dh);
  for (int b = 0; b < B; ++b)
    for (int h = 0; h < H; ++h) {
      float* dst = out.at(b * H + h);
      for (int t = 0; t < T; ++t)
        std::memcpy(dst + (size_t)t * dh, x.row(b, t) + h * dh, dh * sizeof(float));
    }
  return out;
}

Tensor merge_heads(const Tensor& xh, int H, int B, int T, int d) {
  Tensor out(B, T, d);
  merge_heads_acc(xh, &out, H, B, T, d);
  return out;
}

void merge_heads_acc(const Tensor& xh, Tensor* dst, int H, int B, int T, int d) {
  int dh = d / H;
  for (int b = 0; b < B; ++b)
    for (int h = 0; h < H; ++h) {
      const float* src = xh.at(b * H + h);
      for (int t = 0; t < T; ++t)
        for (int i = 0; i < dh; ++i)
          dst->row(b, t)[h * dh + i] += src[(size_t)t * dh + i];
    }
}

void relu_inplace(Tensor& x) {
  for (auto& v : x.d) v = v > 0.f ? v : 0.f;
}

}  // namespace litelt
