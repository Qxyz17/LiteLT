#include "litelm/ops.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
namespace litelm {
// ============================================================================
// BLAS 原语：累加语义（调用方负责清零 C）。
// 三个 gemm 都是「寄存器分块」版本：4 行 × 8 列（sgemm）/ 4 行共享 B 行
// （sgemm_bt、sgemm_tt）。分块只改内存访问顺序，不改算术：
//   - 每个输出元素仍然按 k（或 n）升序累加，向量宽度 8 + 标量尾
//   - 仍然使用 _mm256_fmadd_ps，尾部仍用标量 mul+add
// 因此结果与旧的逐元素标量广播实现逐位一致（用 300K 冒烟 loss 曲线逐行比对验证）。
// 旧实现留在 LITELT_NAIVE_GEMM 宏下，方便对照与回归。
// ============================================================================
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
#if defined(LITELT_NAIVE_GEMM)
// ---------------- 旧实现（对照基线，勿删） ----------------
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
void sgemm_bt(const float* A, const float* B, float* C, int M, int K, int N) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j)
      C[(size_t)i * N + j] += dotf(A + (size_t)i * K, B + (size_t)j * K, K);
}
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
#else
// ---------------- 分块实现（默认） ----------------
// C[M,N] += A[M,K]·B[K,N]：4 行 × 8 列累加器，k 升序
void sgemm(const float* A, const float* B, float* C, int M, int K, int N) {
  const int nb8 = N & ~7;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int i0 = 0; i0 < M; i0 += 4) {
    const int im = std::min(4, M - i0);
    const float* a0 = A + (size_t)i0 * K;
    const float* a1 = a0 + K;
    const float* a2 = a1 + K;
    const float* a3 = a2 + K;
    float* c0 = C + (size_t)i0 * N;
    float* c1 = c0 + N;
    float* c2 = c1 + N;
    float* c3 = c2 + N;
    if (im == 4) {
      for (int j = 0; j < nb8; j += 8) {
#if defined(__AVX2__)
        __m256 x0 = _mm256_loadu_ps(c0 + j);
        __m256 x1 = _mm256_loadu_ps(c1 + j);
        __m256 x2 = _mm256_loadu_ps(c2 + j);
        __m256 x3 = _mm256_loadu_ps(c3 + j);
        for (int k = 0; k < K; ++k) {
          __m256 bv = _mm256_loadu_ps(B + (size_t)k * N + j);
          x0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), bv, x0);
          x1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k]), bv, x1);
          x2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k]), bv, x2);
          x3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k]), bv, x3);
        }
        _mm256_storeu_ps(c0 + j, x0);
        _mm256_storeu_ps(c1 + j, x1);
        _mm256_storeu_ps(c2 + j, x2);
        _mm256_storeu_ps(c3 + j, x3);
#else
        for (int k = 0; k < K; ++k) {
          const float* b = B + (size_t)k * N;
          for (int jj = 0; jj < 8; ++jj) {
            c0[j + jj] += a0[k] * b[j + jj];
            c1[j + jj] += a1[k] * b[j + jj];
            c2[j + jj] += a2[k] * b[j + jj];
            c3[j + jj] += a3[k] * b[j + jj];
          }
        }
#endif
      }
      for (int j = nb8; j < N; ++j)
        for (int k = 0; k < K; ++k) {
          const float bv = B[(size_t)k * N + j];
          c0[j] += a0[k] * bv;
          c1[j] += a1[k] * bv;
          c2[j] += a2[k] * bv;
          c3[j] += a3[k] * bv;
        }
    } else {
      // 余数行（im<4）：逐行，但主循环仍用与旧实现相同的 AVX2+FMA + 标量尾，
      // 否则同一元素的舍入方式不同，逐位等价就断了。
      const float* ar[3] = {a0, a1, a2};
      float* cr[3] = {c0, c1, c2};
      for (int r = 0; r < im; ++r) {
        const float* a = ar[r];
        float* c = cr[r];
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
  }
}
// C[M,N] += A[M,K]·Bᵀ（B 按 [N,K] 存放）：4 行共享同一条 B 行，k 升序
void sgemm_bt(const float* A, const float* B, float* C, int M, int K, int N) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int i0 = 0; i0 < M; i0 += 4) {
    const int im = std::min(4, M - i0);
    const float* a0 = A + (size_t)i0 * K;
    const float* a1 = a0 + K;
    const float* a2 = a1 + K;
    const float* a3 = a2 + K;
    float* c0 = C + (size_t)i0 * N;
    float* c1 = c0 + N;
    float* c2 = c1 + N;
    float* c3 = c2 + N;
    if (im == 4) {
      for (int j = 0; j < N; ++j) {
        const float* b = B + (size_t)j * K;
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#if defined(__AVX2__)
        __m256 x0 = _mm256_setzero_ps(), x1 = _mm256_setzero_ps(),
               x2 = _mm256_setzero_ps(), x3 = _mm256_setzero_ps();
        int k = 0;
        for (; k + 8 <= K; k += 8) {
          __m256 bv = _mm256_loadu_ps(b + k);
          x0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), bv, x0);
          x1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), bv, x1);
          x2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), bv, x2);
          x3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + k), bv, x3);
        }
        alignas(32) float t0[8], t1[8], t2[8], t3[8];
        _mm256_store_ps(t0, x0); _mm256_store_ps(t1, x1);
        _mm256_store_ps(t2, x2); _mm256_store_ps(t3, x3);
        acc0 = t0[0] + t0[1] + t0[2] + t0[3] + t0[4] + t0[5] + t0[6] + t0[7];
        acc1 = t1[0] + t1[1] + t1[2] + t1[3] + t1[4] + t1[5] + t1[6] + t1[7];
        acc2 = t2[0] + t2[1] + t2[2] + t2[3] + t2[4] + t2[5] + t2[6] + t2[7];
        acc3 = t3[0] + t3[1] + t3[2] + t3[3] + t3[4] + t3[5] + t3[6] + t3[7];
        for (; k < K; ++k) {
          acc0 += a0[k] * b[k];
          acc1 += a1[k] * b[k];
          acc2 += a2[k] * b[k];
          acc3 += a3[k] * b[k];
        }
#else
        for (int k = 0; k < K; ++k) {
          acc0 += a0[k] * b[k];
          acc1 += a1[k] * b[k];
          acc2 += a2[k] * b[k];
          acc3 += a3[k] * b[k];
        }
#endif
        c0[j] += acc0; c1[j] += acc1; c2[j] += acc2; c3[j] += acc3;
      }
    } else {
      const float* ar[3] = {a0, a1, a2};
      float* cr[3] = {c0, c1, c2};
      for (int r = 0; r < im; ++r)
        for (int j = 0; j < N; ++j)
          cr[r][j] += dotf(ar[r], B + (size_t)j * K, K);
    }
  }
}
// C[M,K] += Aᵀ·B（A:[N,M]、B:[N,K]）：4 行共享同一条 B 行，n 升序
void sgemm_tt(const float* A, const float* B, float* C, int N, int M, int K) {
  const int kb8 = K & ~7;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int m0 = 0; m0 < M; m0 += 4) {
    const int mm = std::min(4, M - m0);
    float* c0 = C + (size_t)m0 * K;
    float* c1 = c0 + K;
    float* c2 = c1 + K;
    float* c3 = c2 + K;
    if (mm == 4) {
      for (int kb = 0; kb < kb8; kb += 8) {
#if defined(__AVX2__)
        __m256 x0 = _mm256_loadu_ps(c0 + kb);
        __m256 x1 = _mm256_loadu_ps(c1 + kb);
        __m256 x2 = _mm256_loadu_ps(c2 + kb);
        __m256 x3 = _mm256_loadu_ps(c3 + kb);
        for (int n = 0; n < N; ++n) {
          __m256 bv = _mm256_loadu_ps(B + (size_t)n * K + kb);
          const float* an = A + (size_t)n * M + m0;
          x0 = _mm256_fmadd_ps(_mm256_set1_ps(an[0]), bv, x0);
          x1 = _mm256_fmadd_ps(_mm256_set1_ps(an[1]), bv, x1);
          x2 = _mm256_fmadd_ps(_mm256_set1_ps(an[2]), bv, x2);
          x3 = _mm256_fmadd_ps(_mm256_set1_ps(an[3]), bv, x3);
        }
        _mm256_storeu_ps(c0 + kb, x0);
        _mm256_storeu_ps(c1 + kb, x1);
        _mm256_storeu_ps(c2 + kb, x2);
        _mm256_storeu_ps(c3 + kb, x3);
#else
        for (int n = 0; n < N; ++n) {
          const float* an = A + (size_t)n * M + m0;
          const float* b = B + (size_t)n * K;
          for (int k = kb; k < kb + 8; ++k) {
            c0[k] += an[0] * b[k]; c1[k] += an[1] * b[k];
            c2[k] += an[2] * b[k]; c3[k] += an[3] * b[k];
          }
        }
#endif
      }
      // K 的尾部：每个元素仍按 n 升序、原地累加（与旧实现逐位一致）
      for (int k = kb8; k < K; ++k)
        for (int n = 0; n < N; ++n) {
          const float* an = A + (size_t)n * M + m0;
          const float bv = B[(size_t)n * K + k];
          c0[k] += an[0] * bv;
          c1[k] += an[1] * bv;
          c2[k] += an[2] * bv;
          c3[k] += an[3] * bv;
        }
    } else {
      // 余数行（mm<4）：与旧实现相同的 AVX2 主循环 + 标量尾
      float* cr[3] = {c0, c1, c2};
      for (int r = 0; r < mm; ++r) {
        float* c = cr[r];
        for (int n = 0; n < N; ++n) {
          const float av = A[(size_t)n * M + m0 + r];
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
  }
}
#endif  // LITELT_NAIVE_GEMM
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
}  // namespace litelm
