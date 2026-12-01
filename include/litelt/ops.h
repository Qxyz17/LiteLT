#pragma once
#include "tensor.h"

namespace litelt {

// ---- BLAS 原语：全部为「累加」语义（调用方负责清零 C）----
// C[M,N] += A[M,K] · B[K,N]
void sgemm(const float* A, const float* B, float* C, int M, int K, int N);

// C[M,N] += A[M,K] · Bᵀ，其中 B 实际按 [N,K] 行主序存放
void sgemm_bt(const float* A, const float* B, float* C, int M, int K, int N);

// C[M,K] += Aᵀ · B，其中 A 按 [N,M] 存放，B 按 [N,K] 存放
void sgemm_tt(const float* A, const float* B, float* C, int N, int M, int K);

float dotf(const float* a, const float* b, int n);
void softmax_row(float* x, int n);                 // 原地，数值稳定
void add_row_bias(float* y, const float* bias, int rows, int cols);
void colsum_into(const float* dy, float* db, int rows, int cols);  // db += colsum

// 多头切分/合并：(B,T,d) <-> (B*H,T,d/H)
Tensor split_heads(const Tensor& x, int H);
Tensor merge_heads(const Tensor& xh, int H, int B, int T, int d);
void merge_heads_acc(const Tensor& xh, Tensor* dst, int H, int B, int T, int d);
void relu_inplace(Tensor& x);

}  // namespace litelt
