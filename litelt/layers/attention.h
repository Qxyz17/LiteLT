// litelt/layers/attention.h
#pragma once
#include "linear.h"
#include "embedding.h"
#include "../rng.h"
#include <cmath>
#include <vector>
#include <utility>

namespace litelt {

// ---------- FAVOR+ 特征映射共享函数 ----------
// phi(x)=exp(clamp(x*omega - |x|^2/2, -30, 30))。clamp 双向：上溢 inf、
// 下溢整行 0 都会毁掉归一化分母。omega ~ N(0, 1/D) 使 x*omega 方差 ~1。
template <typename S>
MatS<S> phi_map(const MatS<S>& x, const MatS<S>& omega) {
    MatS<S> proj = x * omega;                                   // N×F
    // 必须是编译期列向量（ColS），否则 colwise() 广播无法通过 Eigen 的
    // "vector method on a matrix" 静态断言
    ColS<S> sq = x.array().square().rowwise().sum().matrix();   // N×1
    MatS<S> arg = proj.array().colwise() - sq.array() * S(0.5);
    arg = arg.unaryExpr([](S v) { return std::min(S(30.0), std::max(S(-30.0), v)); });
    return arg.array().exp();
}

// dx = (dphi ⊙ phi)·omega^T - rowsum(dphi⊙phi)·x。
// phi 值必须用 forward 缓存，不可重算（clamp 分段会引入不一致）
template <typename S>
MatS<S> phi_grad(const MatS<S>& x, const MatS<S>& phi_vals,
                 const MatS<S>& dphi, const MatS<S>& omega) {
    MatS<S> g = dphi.cwiseProduct(phi_vals);
    MatS<S> rsum = g.rowwise().sum().matrix();
    return g * omega.transpose() - rsum.replicate(1, x.cols()).cwiseProduct(x);
}

// ---------- LinearAttention ----------
// causal：分子 S_t / 分母 Z_t 双前缀和；backward 从尾向头做反向累加，
// 与 forward 严格对偶。Ss_ 缓存 O(N·F·D) 内存（隐性约束）。
template <typename S>
class LinearAttention : public Layer<S> {
public:
    using Mat = MatS<S>; using Row = RowS<S>;

    Linear<S> q_p, k_p, v_p, o_p;
    Mat omega;                       // 不进注册表（ω 无梯度），但必须序列化
    int D_, F_; bool causal_;

    Mat q_c, k_c, v_c, q_phi, k_phi, out_pre, den_c;   // den_c: N×1
    Mat KV_c; Row Z_c;                                   // non-causal 缓存
    std::vector<Mat> Ss_; std::vector<Row> Zs_;          // causal 前缀和缓存

    LinearAttention(int d, int f, bool causal)
        : q_p(d, d, false), k_p(d, d, false), v_p(d, d, false), o_p(d, d, false),
          D_(d), F_(f), causal_(causal) {
        std::normal_distribution<S> dist(S(0), S(1.0) / std::sqrt(S(d)));
        auto& rng = global_rng().get("init");
        omega.resize(D_, F_);
        for (int i = 0; i < omega.size(); ++i) omega.data()[i] = dist(rng);
    }

    Mat forward(const Mat& x) {
        q_c = q_p.forward(x); k_c = k_p.forward(x); v_c = v_p.forward(x);
        q_phi = phi_map(q_c, omega); k_phi = phi_map(k_c, omega);
        const int N = x.rows();
        out_pre.resize(N, D_); den_c.resize(N, 1);
        if (!causal_) {
            KV_c = k_phi.transpose() * v_c;        // F×D
            Z_c = k_phi.colwise().sum();           // 1×F
            for (int t = 0; t < N; ++t) {
                den_c(t, 0) = (q_phi.row(t) * Z_c.transpose())(0, 0) + S(1e-6);
                out_pre.row(t) = (q_phi.row(t) * KV_c) / den_c(t, 0);
            }
        } else {
            Mat Sacc = Mat::Zero(F_, D_); Row Zacc = Row::Zero(F_);
            Ss_.clear(); Zs_.clear();
            for (int t = 0; t < N; ++t) {
                Sacc.noalias() += k_phi.row(t).transpose() * v_c.row(t);
                Zacc.noalias() += k_phi.row(t);
                den_c(t, 0) = (q_phi.row(t) * Zacc.transpose())(0, 0) + S(1e-6);
                out_pre.row(t) = (q_phi.row(t) * Sacc) / den_c(t, 0);
                Ss_.push_back(Sacc); Zs_.push_back(Zacc);
            }
        }
        return o_p.forward(out_pre);
    }

    Mat backward(const Mat& dout) {
        Mat dpre = o_p.backward(dout);
        const int N = dpre.rows();
        Mat dq_phi = Mat::Zero(N, F_), dk_phi = Mat::Zero(N, F_), dv = Mat::Zero(N, D_);
        if (!causal_) {
            Mat dKV = Mat::Zero(F_, D_); Row dZ = Row::Zero(F_);
            for (int t = 0; t < N; ++t) {
                S inv = S(1) / den_c(t, 0);
                Row dN = dpre.row(t) * inv;                       // 1×D
                S dD = -(dpre.row(t).dot(out_pre.row(t))) * inv;  // -(dy·y)/D
                dq_phi.row(t) = dN * KV_c.transpose() + dD * Z_c;
                dKV.noalias() += q_phi.row(t).transpose() * dN;
                dZ.noalias() += dD * q_phi.row(t);
            }
            dk_phi = v_c * dKV.transpose();
            dk_phi.rowwise() += dZ;
            dv = k_phi * dKV;
        } else {
            // 反向 cumsum：dS_j = Σ_{t>=j} q_t^T dN_t，降序遍历、先累加再取增量梯度
            Mat dSacc = Mat::Zero(F_, D_); Row dZacc = Row::Zero(F_);
            for (int t = N - 1; t >= 0; --t) {
                S inv = S(1) / den_c(t, 0);
                Row dN = dpre.row(t) * inv;
                S dD = -(dpre.row(t).dot(out_pre.row(t))) * inv;
                dq_phi.row(t) = dN * Ss_[t].transpose() + dD * Zs_[t];
                dSacc.noalias() += q_phi.row(t).transpose() * dN;
                dZacc.noalias() += dD * q_phi.row(t);
                dk_phi.row(t) = (dSacc * v_c.row(t).transpose()).transpose() + dZacc;
                dv.row(t) = k_phi.row(t) * dSacc;
            }
        }
        Mat dq = phi_grad(q_c, q_phi, dq_phi, omega);
        Mat dk = phi_grad(k_c, k_phi, dk_phi, omega);
        Mat dx = q_p.backward(dq);
        dx += k_p.backward(dk);
        dx += v_p.backward(dv);
        return dx;
    }

    // ---------- 增量推理（AR KV Cache）----------
    // 只适用于 causal。调用序列：reset_cache() → 逐 token forward_step。
    // 有状态：训练与生成不可混用同一实例路径
    void reset_cache() {
        S_cache_ = Mat::Zero(F_, D_); Z_cache_ = Row::Zero(F_);
    }

    Mat forward_step(const Mat& x_row) {          // x_row: 1×D
        Mat q = q_p.forward(x_row), k = k_p.forward(x_row), v = v_p.forward(x_row);
        Row qphi = phi_map(q, omega).row(0);
        Row kphi = phi_map(k, omega).row(0);
        S_cache_.noalias() += kphi.transpose() * v.row(0);
        Z_cache_.noalias() += kphi;
        S den = (qphi * Z_cache_.transpose())(0, 0) + S(1e-6);
        Mat o = (qphi * S_cache_) / den;           // 1×D
        return o_p.forward(o);
    }

    void attach(ParamRegistry<S>& reg, const std::string& p) override {
        q_p.attach(reg, p + ".q"); k_p.attach(reg, p + ".k");
        v_p.attach(reg, p + ".v"); o_p.attach(reg, p + ".o");
    }

private:
    Mat S_cache_; Row Z_cache_;
};

// ---------- SparseAttention（滑动窗口 + Global Tokens）----------
// allowed(i,j) = (!causal || j<=i) && (global(i) || global(j) || |i-j|<=half)
// 窗口外 attention 权重恒 0，故 softmax 反向公式全域成立
template <typename S>
class SparseAttention : public Layer<S> {
public:
    using Mat = MatS<S>; using Row = RowS<S>;

    Linear<S> q_p, k_p, v_p, o_p;
    int half_; bool causal_;
    std::vector<char> is_global_;

    Mat q_c, k_c, v_c, attn_c;

    SparseAttention(int d, int window, bool causal, const std::vector<int>& globals)
        : q_p(d, d, false), k_p(d, d, false), v_p(d, d, false), o_p(d, d, false),
          half_(window / 2), causal_(causal) {
        is_global_.assign(4096, 0);
        for (int g : globals) if (g >= 0 && g < (int)is_global_.size()) is_global_[g] = 1;
    }

    bool allowed(int i, int j) const {
        if (causal_ && j > i) return false;
        if (i < (int)is_global_.size() && is_global_[i]) return true;
        if (j < (int)is_global_.size() && is_global_[j]) return true;
        return std::abs(i - j) <= half_;
    }

    Mat forward(const Mat& x) {
        q_c = q_p.forward(x); k_c = k_p.forward(x); v_c = v_p.forward(x);
        const int L = x.rows(), D = x.cols();
        Mat out = Mat::Zero(L, D);
        attn_c = Mat::Zero(L, L);
        S scale = S(1) / std::sqrt(S(D));
        for (int i = 0; i < L; ++i) {
            Row sc = (k_c * q_c.row(i).transpose()).transpose() * scale;   // 1×L
            for (int j = 0; j < L; ++j) if (!allowed(i, j)) sc(j) = S(-1e30);
            S mx = sc.maxCoeff();
            Row e = sc.unaryExpr([mx](S v) { return std::exp(v - mx); });
            // 分母不能加 eps：softmax 的雅可比 A(δ-A) 只在 A=e/Σe 时成立，
            // 加了常数项后 backward 与 forward 就不再是同一函数（Σe≥1，本无需 eps）
            S sum = std::max(e.sum(), S(1e-30));
            attn_c.row(i) = e / sum;
            out.row(i) = attn_c.row(i) * v_c;
        }
        return o_p.forward(out);
    }

    Mat backward(const Mat& dout) {
        Mat d_out = o_p.backward(dout);
        const int L = d_out.rows(), D = d_out.cols();
        Mat dq = Mat::Zero(L, D), dk = Mat::Zero(L, D), dv = Mat::Zero(L, D);
        S scale = S(1) / std::sqrt(S(D));
        for (int i = 0; i < L; ++i) {
            Row dO = d_out.row(i);
            Row A = attn_c.row(i);
            dv += A.transpose() * dO;                          // L×1 × 1×D
            Row dA = dO * v_c.transpose();                     // 1×L
            S s = A.cwiseProduct(dA).sum();
            Row dS = A.cwiseProduct(dA - Row::Constant(L, s));
            dq.row(i) = dS * k_c * scale;
            dk += dS.transpose() * q_c.row(i) * scale;
        }
        Mat dx = q_p.backward(dq);
        dx += k_p.backward(dk);
        dx += v_p.backward(dv);
        return dx;
    }

    void attach(ParamRegistry<S>& reg, const std::string& p) override {
        q_p.attach(reg, p + ".q"); k_p.attach(reg, p + ".k");
        v_p.attach(reg, p + ".v"); o_p.attach(reg, p + ".o");
    }
};

// ---------- CrossAttention ----------
// Q 来自解码器 x，K/V 来自编码器 mem；non-causal。
// set_mem 缓存 KV/Z 供 AR 增量复用；训练路径每次 forward 重算
template <typename S>
class CrossAttention : public Layer<S> {
public:
    using Mat = MatS<S>; using Row = RowS<S>;

    Linear<S> q_p, k_p, v_p, o_p;
    Mat omega;
    int D_, F_;
    Mat q_c, k_c, v_c, q_phi, k_phi, out_pre, den_c, KV_c;
    Row Z_c;

    CrossAttention(int d, int f)
        : q_p(d, d, false), k_p(d, d, false), v_p(d, d, false), o_p(d, d, false),
          D_(d), F_(f) {
        std::normal_distribution<S> dist(S(0), S(1.0) / std::sqrt(S(d)));
        auto& rng = global_rng().get("init");
        omega.resize(D_, F_);
        for (int i = 0; i < omega.size(); ++i) omega.data()[i] = dist(rng);
    }

    void set_mem(const Mat& mem) {
        k_c = k_p.forward(mem); v_c = v_p.forward(mem);
        k_phi = phi_map(k_c, omega);
        KV_c = k_phi.transpose() * v_c;
        Z_c = k_phi.colwise().sum();
    }

    Mat forward(const Mat& x, const Mat& mem) {
        set_mem(mem);
        return forward_q_only(x);
    }

    Mat forward_q_only(const Mat& x) {
        q_c = q_p.forward(x);
        q_phi = phi_map(q_c, omega);
        const int N = x.rows();
        out_pre.resize(N, D_); den_c.resize(N, 1);
        for (int t = 0; t < N; ++t) {
            den_c(t, 0) = (q_phi.row(t) * Z_c.transpose())(0, 0) + S(1e-6);
            out_pre.row(t) = (q_phi.row(t) * KV_c) / den_c(t, 0);
        }
        return o_p.forward(out_pre);
    }

    // AR 增量：需先 set_mem(mem)
    Mat forward_step(const Mat& x_row) { return forward_q_only(x_row); }

    std::pair<Mat, Mat> backward(const Mat& dout) {   // {dx, dmem}
        Mat dpre = o_p.backward(dout);
        const int N = dpre.rows();
        Mat dq_phi = Mat::Zero(N, F_), dk_phi = Mat::Zero(k_phi.rows(), F_),
            dv = Mat::Zero(v_c.rows(), D_);
        Mat dKV = Mat::Zero(F_, D_); Row dZ = Row::Zero(F_);
        for (int t = 0; t < N; ++t) {
            S inv = S(1) / den_c(t, 0);
            Row dN = dpre.row(t) * inv;
            S dD = -(dpre.row(t).dot(out_pre.row(t))) * inv;
            dq_phi.row(t) = dN * KV_c.transpose() + dD * Z_c;
            dKV.noalias() += q_phi.row(t).transpose() * dN;
            dZ.noalias() += dD * q_phi.row(t);
        }
        dk_phi = v_c * dKV.transpose();
        dk_phi.rowwise() += dZ;
        dv = k_phi * dKV;
        Mat dq = phi_grad(q_c, q_phi, dq_phi, omega);
        Mat dk = phi_grad(k_c, k_phi, dk_phi, omega);
        Mat dx = q_p.backward(dq);
        Mat dmem = k_p.backward(dk);
        dmem += v_p.backward(dv);
        return {dx, dmem};
    }

    void attach(ParamRegistry<S>& reg, const std::string& p) override {
        q_p.attach(reg, p + ".q"); k_p.attach(reg, p + ".k");
        v_p.attach(reg, p + ".v"); o_p.attach(reg, p + ".o");
    }
};

}
