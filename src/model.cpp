#include "litelm/model.h"
#include "litelm/ops.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
namespace litelm {
// ---------- 通用层原语 ----------
// 带偏置版本
static void linb_fwd(const Tensor& x, const Param* W, const Param* bias, Tensor& y) {
  int B = x.b, T = x.r, in = x.c, out = (int)W->w.c;
  y = Tensor(B, T, out);
  // x 是 (B,T,in) 连续内存 ⇒ 直接按 B*T 行做一次 gemm（原来按 batch 逐次调用，
  // 每步多 8 倍 fork/join 与重复读 W；算术顺序不变，结果逐位一致）
  sgemm(x.d.data(), W->w.d.data(), y.d.data(), B * T, in, out);
  add_row_bias(y.d.data(), bias->w.d.data(), (size_t)B * T, out);
}
static void linb_bwd(const Tensor& x, Param* W, Param* bias,
                     const Tensor& dy, Tensor& dx) {
  int B = x.b, T = x.r, in = x.c, out = (int)dy.c;
  int N = B * T;
  dx = x.like();           // 零
  sgemm_bt(dy.d.data(), W->w.d.data(), dx.d.data(), N, out, in);   // dx += dy·Wᵀ
  sgemm_tt(x.d.data(), dy.d.data(), W->g.d.data(), N, in, out);    // dW += xᵀ·dy
  colsum_into(dy.d.data(), bias->g.d.data(), N, out);
}
static void ln_fwd(const Tensor& x, const Param* g, const Param* b,
                   Tensor& y, Tensor& mean, Tensor& rstd) {
  int B = x.b, T = x.r, D = x.c, N = B * T;
  y = x.like(); mean = Tensor(B, T, 1); rstd = Tensor(B, T, 1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int n = 0; n < N; ++n) {
    const float* xi = x.d.data() + (size_t)n * D;
    float* yi = y.d.data() + (size_t)n * D;
    float mu = 0.f;
    for (int i = 0; i < D; ++i) mu += xi[i];
    mu /= D;
    float var = 0.f;
    for (int i = 0; i < D; ++i) var += (xi[i] - mu) * (xi[i] - mu);
    float rs = 1.f / std::sqrt(var / D + 1e-5f);
    mean.d[n] = mu; rstd.d[n] = rs;
    for (int i = 0; i < D; ++i)
      yi[i] = (xi[i] - mu) * rs * g->w.d[i] + b->w.d[i];
  }
}
static void ln_bwd(const Tensor& x, Param* gp, Param* bp,
                   const Tensor& dy, const Tensor& mean, const Tensor& rstd,
                   Tensor& dx) {
  int B = x.b, T = x.r, D = x.c, N = B * T;
  Tensor dxh = x.like();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int n = 0; n < N; ++n) {
    const float* xi = x.d.data() + (size_t)n * D;
    const float* dyi = dy.d.data() + (size_t)n * D;
    float* dxi = dxh.d.data() + (size_t)n * D;
    float mu = mean.d[n], rs = rstd.d[n];
    for (int i = 0; i < D; ++i) {
      float xh = (xi[i] - mu) * rs;
      dxi[i] = dyi[i] * gp->w.d[i];                 // dx̂ = dy⊙γ
      // 梯度累加（临界区由上层 OpenMP 单线程调用保证；此处先写局部）
    }
  }
  // dγ/dβ（串行累加，避免竞争）
  for (int n = 0; n < N; ++n) {
    const float* xi = x.d.data() + (size_t)n * D;
    const float* dyi = dy.d.data() + (size_t)n * D;
    float mu = mean.d[n], rs = rstd.d[n];
    for (int i = 0; i < D; ++i) {
      float xh = (xi[i] - mu) * rs;
      gp->g.d[i] += dyi[i] * xh;
      bp->g.d[i] += dyi[i];
    }
  }
  dx = x.like();
  for (int n = 0; n < N; ++n) {
    const float* dxi = dxh.d.data() + (size_t)n * D;
    const float* xi = x.d.data() + (size_t)n * D;
    float* dxo = dx.d.data() + (size_t)n * D;
    float mu = mean.d[n], rs = rstd.d[n];
    float m1 = 0.f, m2 = 0.f;
    for (int i = 0; i < D; ++i) {
      m1 += dxi[i];
      m2 += dxi[i] * (xi[i] - mu) * rs;
    }
    m1 /= D; m2 /= D;
    for (int i = 0; i < D; ++i)
      dxo[i] = rs * (dxi[i] - m1 - (xi[i] - mu) * rs * m2);
  }
}
static void drop_fwd(Tensor& x, RNG& rng, float p, Tensor& mask) {
  mask = Tensor(x.b, x.r, x.c);
  float keep = 1.f - p, scale = 1.f / keep;
  for (size_t i = 0; i < x.d.size(); ++i) {
    float m = (rng.uniform() < keep) ? scale : 0.f;
    mask.d[i] = m; x.d[i] *= m;
  }
}
static void drop_bwd(Tensor& dx, const Tensor& mask) {
  for (size_t i = 0; i < dx.d.size(); ++i) dx.d[i] *= mask.d[i];
}
// ---------- FAVOR+ 正特征 ----------
// φ_r(x) = exp(w_r·x − ‖x‖²/2) / √m
static void phi_features(const float* X, float* Phi, const float* Wf,
                         int T, int dh, int m) {
  float invs = 1.f / std::sqrt((float)m);
  // 与解码器 softmax 的 1/√dh 对齐：φ(x)=exp(w·x/√dh − ‖x‖²/(2dh))/√m
  // LITELT_LEGACY_PHI=1 可复现「无缩放」旧实现，用于消融对照（核与解码器不一致，勿用于正式训练）
#if defined(LITELT_LEGACY_PHI) && LITELT_LEGACY_PHI
  const float invd = 1.f, invd2 = 1.f;
#else
  const float invd = 1.f / std::sqrt((float)dh);
  const float invd2 = invd * invd;
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int i = 0; i < T; ++i) {
    const float* x = X + (size_t)i * dh;
    float n2 = 0.f;
    for (int d = 0; d < dh; ++d) n2 += x[d] * x[d];
    for (int a = 0; a < m; ++a) {
      float e = dotf(Wf + (size_t)a * dh, x, dh) * invd - 0.5f * n2 * invd2;
      e = std::max(-30.f, std::min(30.f, e));
      Phi[(size_t)i * m + a] = std::exp(e) * invs;
    }
  }
}
// φ 的反向：dX[i,d] = Σ_a u[i,a]·w[a,d] − s_i·X[i,d]，u = dΦ⊙Φ
static void phi_backward(const Tensor& dPhi, const Tensor& Phi, const float* Wf,
                         const Tensor& X, Tensor& dX) {
  int T = X.r, dh = X.c, m = Phi.c;
#if defined(LITELT_LEGACY_PHI) && LITELT_LEGACY_PHI
  const float invd = 1.f, invd2 = 1.f;
#else
  const float invd = 1.f / std::sqrt((float)dh);
  const float invd2 = invd * invd;
#endif
  dX = X.like();
  Tensor u = dPhi.like();
  for (size_t i = 0; i < dPhi.d.size(); ++i) u.d[i] = dPhi.d[i] * Phi.d[i];
  sgemm(u.d.data(), Wf, dX.d.data(), T, m, dh);   // dX += u·Wf
  for (size_t i = 0; i < dX.d.size(); ++i) dX.d[i] *= invd;   // 链式 ×1/√dh
  for (int i = 0; i < T; ++i) {
    float s = 0.f;
    for (int a = 0; a < m; ++a) s += u.d[(size_t)i * m + a];
    for (int d = 0; d < dh; ++d)
      dX.d[(size_t)i * dh + d] -= s * X.d[(size_t)i * dh + d] * invd2;
  }
}
// ---------- 稀疏因果自注意（滑窗 + 全局token，逐头） ----------
static void sparse_attn_fwd(const Tensor& Qh, const Tensor& Kh, const Tensor& Vh,
                            int window, int nGlobal, Tensor& y) {
  int T = Qh.r, dh = Qh.c;
  y = Qh.like();
  float scale = 1.f / std::sqrt((float)dh);
  std::vector<int> js; js.reserve(window + nGlobal + 1);
  for (int i = 0; i < T; ++i) {
    js.clear();
    for (int j = 0; j <= i; ++j)
      if (j < nGlobal || j >= i - window || j == i) js.push_back(j);
    const float* q = Qh.row(0, i);
    float s[512], mx = -1e30f;
    int n = (int)js.size();
    for (int k = 0; k < n; ++k) {
      s[k] = dotf(q, Kh.row(0, js[k]), dh) * scale;
      mx = std::max(mx, s[k]);
    }
    float sum = 0.f;
    for (int k = 0; k < n; ++k) { s[k] = std::exp(s[k] - mx); sum += s[k]; }
    float* out = y.row(0, i);
    for (int d = 0; d < dh; ++d) out[d] = 0.f;
    for (int k = 0; k < n; ++k) {
      float p = s[k] / sum;
      const float* v = Vh.row(0, js[k]);
      for (int d = 0; d < dh; ++d) out[d] += p * v[d];
    }
  }
}
static void sparse_attn_bwd(const Tensor& Qh, const Tensor& Kh, const Tensor& Vh,
                            const Tensor& dY, int window, int nGlobal,
                            Tensor& dQ, Tensor& dK, Tensor& dV) {
  int T = Qh.r, dh = Qh.c;
  dQ = Qh.like(); dK = Kh.like(); dV = Vh.like();
  float scale = 1.f / std::sqrt((float)dh);
  std::vector<int> js;
  for (int i = 0; i < T; ++i) {
    js.clear();
    for (int j = 0; j <= i; ++j)
      if (j < nGlobal || j >= i - window || j == i) js.push_back(j);
    const float* q = Qh.row(0, i);
    int n = (int)js.size();
    float s[512], mx = -1e30f;
    for (int k = 0; k < n; ++k) {
      s[k] = dotf(q, Kh.row(0, js[k]), dh) * scale;
      mx = std::max(mx, s[k]);
    }
    float sum = 0.f;
    for (int k = 0; k < n; ++k) { s[k] = std::exp(s[k] - mx); sum += s[k]; }
    for (int k = 0; k < n; ++k) s[k] /= sum;
    const float* dy = dY.row(0, i);
    // dp_k = v_k · dY
    float dp[512];
    for (int k = 0; k < n; ++k) dp[k] = dotf(Vh.row(0, js[k]), dy, dh);
    float dsum = 0.f;
    for (int k = 0; k < n; ++k) dsum += s[k] * dp[k];
    float* dqi = dQ.row(0, i);
    for (int k = 0; k < n; ++k) {
      float ds = s[k] * (dp[k] - dsum);
      const float* kj = Kh.row(0, js[k]);
      float* dkj = dK.row(0, js[k]);
      float* dvj = dV.row(0, js[k]);
      for (int d = 0; d < dh; ++d) {
        dqi[d] += ds * kj[d] * scale;
        dkj[d] += ds * q[d] * scale;
        dvj[d] += s[k] * dy[d];
      }
    }
  }
}
// ---------- 构造 ----------
LiteLM::LiteLM(const Config& c) : cfg(c) {
  int d = c.d_model, V = c.vocab, F = c.d_ff, L = c.max_len;
  RNG rng(c.seed);
  auto mk = [&](const std::string& n, int r, int cc, float stdv) {
    Param* p = reg.add(n, r, cc);
    fill_normal(p->w.d, stdv, rng);
    return p;
  };
  auto mkz = [&](const std::string& n, int r, int cc) {
    return reg.add(n, r, cc);
  };
  E = mk("emb", V, d, 0.02f);
  P = mk("pos", L, d, 0.02f);
  lnfG = mkz("lnf_g", 1, d); std::fill(lnfG->w.d.begin(), lnfG->w.d.end(), 1.f);
  lnfB = mkz("lnf_b", 1, d);
  headB = mkz("head_b", 1, V);
  for (int i = 0; i < c.n_enc; ++i) {
    EncBlock B;
    B.ln1G = mkz("e" + std::to_string(i) + ".ln1g", 1, d);
    std::fill(B.ln1G->w.d.begin(), B.ln1G->w.d.end(), 1.f);
    B.ln1B = mkz("e" + std::to_string(i) + ".ln1b", 1, d);
    B.Wq = mk("e" + std::to_string(i) + ".wq", d, d, 0.02f);
    B.bq = mkz("e" + std::to_string(i) + ".bq", 1, d);
    B.Wk = mk("e" + std::to_string(i) + ".wk", d, d, 0.02f);
    B.bk = mkz("e" + std::to_string(i) + ".bk", 1, d);
    B.Wv = mk("e" + std::to_string(i) + ".wv", d, d, 0.02f);
    B.bv = mkz("e" + std::to_string(i) + ".bv", 1, d);
    B.Wo = mk("e" + std::to_string(i) + ".wo", d, d, 0.02f);
    B.bo = mkz("e" + std::to_string(i) + ".bo", 1, d);
    B.ln2G = mkz("e" + std::to_string(i) + ".ln2g", 1, d);
    std::fill(B.ln2G->w.d.begin(), B.ln2G->w.d.end(), 1.f);
    B.ln2B = mkz("e" + std::to_string(i) + ".ln2b", 1, d);
    B.W1 = mk("e" + std::to_string(i) + ".w1", d, F, 0.02f);
    B.b1 = mkz("e" + std::to_string(i) + ".b1", 1, F);
    B.W2 = mk("e" + std::to_string(i) + ".w2", F, d, 0.02f);
    B.b2 = mkz("e" + std::to_string(i) + ".b2", 1, d);
    // FAVOR+ 固定随机特征：H × m × dh
    int H = c.n_heads, dh = d / H, m = c.feat;
    B.feat.resize((size_t)H * m * dh);
    fill_normal(B.feat, 1.f, rng);
    enc.push_back(std::move(B));
  }
  for (int i = 0; i < c.n_dec; ++i) {
    DecBlock B;
    std::string p = "d" + std::to_string(i) + ".";
    B.ln1G = mkz(p + "ln1g", 1, d);
    std::fill(B.ln1G->w.d.begin(), B.ln1G->w.d.end(), 1.f);
    B.ln1B = mkz(p + "ln1b", 1, d);
    B.Wq = mk(p + "wq", d, d, 0.02f); B.bq = mkz(p + "bq", 1, d);
    B.Wk = mk(p + "wk", d, d, 0.02f); B.bk = mkz(p + "bk", 1, d);
    B.Wv = mk(p + "wv", d, d, 0.02f); B.bv = mkz(p + "bv", 1, d);
    B.Wo = mk(p + "wo", d, d, 0.02f); B.bo = mkz(p + "bo", 1, d);
    B.ln2G = mkz(p + "ln2g", 1, d);
    std::fill(B.ln2G->w.d.begin(), B.ln2G->w.d.end(), 1.f);
    B.ln2B = mkz(p + "ln2b", 1, d);
    B.Cq = mk(p + "cq", d, d, 0.02f); B.bcq = mkz(p + "bcq", 1, d);
    B.Ck = mk(p + "ck", d, d, 0.02f); B.bck = mkz(p + "bck", 1, d);
    B.Cv = mk(p + "cv", d, d, 0.02f); B.bcv = mkz(p + "bcv", 1, d);
    B.Co = mk(p + "co", d, d, 0.02f); B.bco = mkz(p + "bco", 1, d);
    B.ln3G = mkz(p + "ln3g", 1, d);
    std::fill(B.ln3G->w.d.begin(), B.ln3G->w.d.end(), 1.f);
    B.ln3B = mkz(p + "ln3b", 1, d);
    B.W1 = mk(p + "w1", d, F, 0.02f); B.b1 = mkz(p + "b1", 1, F);
    B.W2 = mk(p + "w2", F, d, 0.02f); B.b2 = mkz(p + "b2", 1, d);
    dec.push_back(std::move(B));
  }
}
// ---------- 编码器（线性注意力） ----------
Tensor LiteLM::forward_enc(const Ids& ids, bool train, RNG* rng,
                            std::vector<EncCache>* cache, const std::vector<uint8_t>* valid) {
  int B = ids.b, S = ids.t, d = cfg.d_model, H = cfg.n_heads, dh = d / H,
      m = cfg.feat;
  if (S > cfg.max_len) {
    std::fprintf(stderr, "FATAL: encoder len %d > max_len %d\n", S, cfg.max_len);
    std::abort();
  }
  Tensor x(B, S, d);
  for (int b = 0; b < B; ++b)
    for (int s = 0; s < S; ++s) {
      int id = ids.at(b, s);
      std::memcpy(x.row(b, s), E->w.d.data() + (size_t)std::min(id, cfg.vocab - 1) * d,
                  d * sizeof(float));
      for (int i = 0; i < d; ++i) x.row(b, s)[i] += P->w.d[(size_t)s * d + i];
    }
  if (cache) cache->resize(cfg.n_enc);
  for (int i = 0; i < cfg.n_enc; ++i) {
    EncCache local;
    EncCache& cc = cache ? (*cache)[i] : local;
    cc.xin = x;
    ln_fwd(x, enc[i].ln1G, enc[i].ln1B, cc.ln1, cc.ln1m, cc.ln1r);
    linb_fwd(cc.ln1, enc[i].Wq, enc[i].bq, cc.Q);
    linb_fwd(cc.ln1, enc[i].Wk, enc[i].bk, cc.K);
    linb_fwd(cc.ln1, enc[i].Wv, enc[i].bv, cc.V);
    cc.Qh = split_heads(cc.Q, H);
    cc.Kh = split_heads(cc.K, H);
    cc.Vh = split_heads(cc.V, H);
    // ---- 线性注意力：y_i = Φq_i S / (Φq_i z + ε) ----
    cc.phiQ = Tensor(B * H, S, m);
    cc.phiK = Tensor(B * H, S, m);
    cc.S = Tensor(B * H, m, dh);
    cc.z = Tensor(B * H, 1, m);
    cc.num = Tensor(B * H, S, dh);
    cc.den = Tensor(B * H, S, 1);
    Tensor attnH(B * H, S, dh);
    for (int bh = 0; bh < B * H; ++bh) {
      const float* Wf = enc[i].feat.data() + (size_t)(bh % H) * m * dh;
      phi_features(cc.Qh.at(bh), cc.phiQ.at(bh), Wf, S, dh, m);
      phi_features(cc.Kh.at(bh), cc.phiK.at(bh), Wf, S, dh, m);
      // pad 行置零（不让 PAD 键参与 S/z）
      if (valid) {
        int b = bh / H;
        for (int s = 0; s < S; ++s)
          if (!(*valid)[(size_t)b * S + s])
            std::memset(cc.phiK.at(bh) + (size_t)s * m, 0, m * sizeof(float));
      }
      sgemm_tt(cc.phiK.at(bh), cc.Vh.at(bh), cc.S.at(bh), S, m, dh);  // S = ΦkᵀV
      float* z = cc.z.at(bh);
      for (int s = 0; s < S; ++s)
        for (int a = 0; a < m; ++a) z[a] += cc.phiK.at(bh)[(size_t)s * m + a];
      sgemm(cc.phiQ.at(bh), cc.S.at(bh), cc.num.at(bh), S, m, dh);   // num = Φq·S
      for (int s = 0; s < S; ++s) {
        const float* pq = cc.phiQ.at(bh) + (size_t)s * m;
        float den = 1e-6f;
        for (int a = 0; a < m; ++a) den += pq[a] * z[a];
        cc.den.at(bh)[s] = den;
        float inv = 1.f / den;
        for (int dd = 0; dd < dh; ++dd)
          attnH.at(bh)[(size_t)s * dh + dd] = cc.num.at(bh)[(size_t)s * dh + dd] * inv;
      }
    }
    cc.attnH = attnH;
    cc.attn = merge_heads(attnH, H, B, S, d);
    linb_fwd(cc.attn, enc[i].Wo, enc[i].bo, cc.attnOut);
    if (train && rng) drop_fwd(cc.attnOut, *rng, cfg.dropout, cc.dropA);
    else cc.dropA = Tensor(1, 1, 1);
    Tensor x1(B, S, d);
    for (size_t k = 0; k < x.d.size(); ++k) x1.d[k] = x.d[k] + cc.attnOut.d[k];
    cc.x1 = x1;
    ln_fwd(x1, enc[i].ln2G, enc[i].ln2B, cc.ln2, cc.ln2m, cc.ln2r);
    linb_fwd(cc.ln2, enc[i].W1, enc[i].b1, cc.ff1);
    relu_inplace(cc.ff1);
    linb_fwd(cc.ff1, enc[i].W2, enc[i].b2, cc.ffn);
    if (train && rng) drop_fwd(cc.ffn, *rng, cfg.dropout, cc.dropF);
    else cc.dropF = Tensor(1, 1, 1);
    Tensor xout(B, S, d);
    for (size_t k = 0; k < x1.d.size(); ++k) xout.d[k] = x1.d[k] + cc.ffn.d[k];
    cc.out = xout;
    x = xout;
  }
  return x;
}
// ---------- 解码器（稀疏因果自注意 + 交叉注意 + FFN） ----------
Tensor LiteLM::forward_dec(const Ids& decIn, const Tensor& encOut, bool train,
                           RNG* rng, std::vector<DecCache>* cache,
                           const std::vector<uint8_t>* srcValid) {
  int B = decIn.b, T = decIn.t, S = encOut.r, d = cfg.d_model,
      H = cfg.n_heads, dh = d / H;
  if (T > cfg.max_len) {
    std::fprintf(stderr, "FATAL: decoder len %d > max_len %d\n", T, cfg.max_len);
    std::abort();
  }
  Tensor x(B, T, d);
  for (int b = 0; b < B; ++b)
    for (int t = 0; t < T; ++t) {
      int id = decIn.at(b, t);
      std::memcpy(x.row(b, t), E->w.d.data() + (size_t)std::min(id, cfg.vocab - 1) * d,
                  d * sizeof(float));
      for (int i = 0; i < d; ++i) x.row(b, t)[i] += P->w.d[(size_t)t * d + i];
    }
  if (cache) cache->resize(cfg.n_dec);
  for (int i = 0; i < cfg.n_dec; ++i) {
    DecCache C;
    DecCache& cc = cache ? (*cache)[i] : C;
    cc.xin = x;
    ln_fwd(x, dec[i].ln1G, dec[i].ln1B, cc.ln1, cc.ln1m, cc.ln1r);
    linb_fwd(cc.ln1, dec[i].Wq, dec[i].bq, cc.Q);
    linb_fwd(cc.ln1, dec[i].Wk, dec[i].bk, cc.K);
    linb_fwd(cc.ln1, dec[i].Wv, dec[i].bv, cc.V);
    cc.Qh = split_heads(cc.Q, H);
    cc.Kh = split_heads(cc.K, H);
    cc.Vh = split_heads(cc.V, H);
    Tensor attnH(B * H, T, dh);
    for (int bh = 0; bh < B * H; ++bh) {
      Tensor qh(1, T, dh), kh(1, T, dh), vh(1, T, dh), yh;
      std::memcpy(qh.d.data(), cc.Qh.at(bh), qh.d.size() * sizeof(float));
      std::memcpy(kh.d.data(), cc.Kh.at(bh), kh.d.size() * sizeof(float));
      std::memcpy(vh.d.data(), cc.Vh.at(bh), vh.d.size() * sizeof(float));
      sparse_attn_fwd(qh, kh, vh, cfg.window, cfg.n_global, yh);
      std::memcpy(attnH.at(bh), yh.d.data(), yh.d.size() * sizeof(float));
    }
    cc.attnH = attnH;
    cc.attn = merge_heads(attnH, H, B, T, d);
    linb_fwd(cc.attn, dec[i].Wo, dec[i].bo, cc.attnOut);
    if (train && rng) drop_fwd(cc.attnOut, *rng, cfg.dropout, cc.dropA);
    else cc.dropA = Tensor(1, 1, 1);
    Tensor x1(B, T, d);
    for (size_t k = 0; k < x.d.size(); ++k) x1.d[k] = x.d[k] + cc.attnOut.d[k];
    cc.x1 = x1;
    // ---- 交叉注意 ----
    ln_fwd(x1, dec[i].ln2G, dec[i].ln2B, cc.ln2, cc.ln2m, cc.ln2r);
    linb_fwd(cc.ln2, dec[i].Cq, dec[i].bcq, cc.CQ);
    linb_fwd(encOut, dec[i].Ck, dec[i].bck, cc.CK);
    linb_fwd(encOut, dec[i].Cv, dec[i].bcv, cc.CV);
    cc.CQh = split_heads(cc.CQ, H);
    Tensor CKh = split_heads(cc.CK, H), CVh = split_heads(cc.CV, H);
    cc.CKh = CKh; cc.CVh = CVh;
    cc.probs = Tensor(B * H, T, S);
    Tensor crossH(B * H, T, dh);
    float scale = 1.f / std::sqrt((float)dh);
    for (int bh = 0; bh < B * H; ++bh) {
      Tensor sc(1, T, S);
      sgemm_bt(cc.CQh.at(bh), CKh.at(bh), sc.d.data(), T, dh, S);
      int b = bh / H;
      for (int t = 0; t < T; ++t)
        for (int s = 0; s < S; ++s)
          sc.d[(size_t)t * S + s] *= scale;
      if (srcValid)
        for (int t = 0; t < T; ++t)
          for (int s = 0; s < S; ++s)
            if (!(*srcValid)[(size_t)b * S + s])
              sc.d[(size_t)t * S + s] = -1e30f;
      for (int t = 0; t < T; ++t)
        softmax_row(sc.d.data() + (size_t)t * S, S);
      std::memcpy(cc.probs.at(bh), sc.d.data(), (size_t)T * S * sizeof(float));
      sgemm(sc.d.data(), CVh.at(bh), crossH.at(bh), T, S, dh);
    }
    cc.crossH = crossH;
    cc.cross = merge_heads(crossH, H, B, T, d);
    linb_fwd(cc.cross, dec[i].Co, dec[i].bco, cc.crossOut);
    if (train && rng) drop_fwd(cc.crossOut, *rng, cfg.dropout, cc.dropC);
    else cc.dropC = Tensor(1, 1, 1);
    Tensor x2(B, T, d);
    for (size_t k = 0; k < x1.d.size(); ++k) x2.d[k] = x1.d[k] + cc.crossOut.d[k];
    cc.x2 = x2;
    // ---- FFN ----
    ln_fwd(x2, dec[i].ln3G, dec[i].ln3B, cc.ln3, cc.ln3m, cc.ln3r);
    linb_fwd(cc.ln3, dec[i].W1, dec[i].b1, cc.ff1);
    relu_inplace(cc.ff1);
    linb_fwd(cc.ff1, dec[i].W2, dec[i].b2, cc.ffn);
    if (train && rng) drop_fwd(cc.ffn, *rng, cfg.dropout, cc.dropF);
    else cc.dropF = Tensor(1, 1, 1);
    Tensor x3(B, T, d);
    for (size_t k = 0; k < x2.d.size(); ++k) x3.d[k] = x2.d[k] + cc.ffn.d[k];
    cc.out = x3;
    x = x3;
  }
  return x;
}
Tensor LiteLM::logits_of(const Tensor& h) {
  int B = h.b, T = h.r, V = cfg.vocab;
  Tensor lg(B, T, V);
  sgemm_bt(h.d.data(), E->w.d.data(), lg.d.data(), B * T, h.c, V);
  add_row_bias(lg.d.data(), headB->w.d.data(), (size_t)B * T, V);
  return lg;
}
Tensor LiteLM::encode(const Ids& src) {
  std::vector<uint8_t> valid((size_t)src.b * src.t, 1);
  for (size_t i = 0; i < valid.size(); ++i)
    valid[i] = src.v[i] != TOK_PAD;
  return forward_enc(src, false, nullptr, nullptr, &valid);
}
Tensor LiteLM::decode_parallel(const Tensor& encOut, const Ids& decIn,
                                 const std::vector<uint8_t>* srcValid) {
  Tensor h = forward_dec(decIn, encOut, false, nullptr, nullptr, srcValid);
  Tensor y, m, r;
  ln_fwd(h, lnfG, lnfB, y, m, r);
  return logits_of(y);
}
// ---------- 解码器输入拼装（与 decoder 目标拼装规格一一对应） ----------
// D_in = <assistant> + R，然后才是 PAD：回复字节 (0..255) 原样平移，
// <eos>/<pad> 作为目标出现过之后不再进输入（EOS 只是目标，永不作为输入）。
void build_dec_in(const Ids& tgt, Ids& decIn) {
  int B = tgt.b, T = tgt.t;
  decIn = Ids(B, T);
  for (int b = 0; b < B; ++b) {
    decIn.at(b, 0) = TOK_ASST;                       // 起始符号
    for (int t = 1; t < T; ++t) {
      int prev = tgt.at(b, t - 1);
      decIn.at(b, t) = (prev >= 0 && prev < TOK_PAD) ? prev : TOK_PAD;
    }
  }
}
// ---------- 训练一步 ----------
float LiteLM::train_batch(const Ids& src, const Ids& tgt, bool nar, RNG& rng) {
  int B = src.b, S = src.t, T = tgt.t, V = cfg.vocab, d = cfg.d_model;
  std::vector<uint8_t> srcValid((size_t)B * S), tgtValid((size_t)B * T);
  for (size_t i = 0; i < srcValid.size(); ++i) srcValid[i] = src.v[i] != TOK_PAD;
  for (size_t i = 0; i < tgtValid.size(); ++i) tgtValid[i] = tgt.v[i] != TOK_PAD;
  std::vector<EncCache> ec;
  Tensor encOut = forward_enc(src, true, &rng, &ec, &srcValid);
  Ids decIn;
  if (nar) {
    decIn = Ids(B, T);
    for (int b = 0; b < B; ++b)
      for (int t = 0; t < T; ++t) {
        int y = tgt.at(b, t);
        decIn.at(b, t) = (y != TOK_PAD && rng.uniform() < cfg.mask_ratio) ? TOK_MASK : y;
      }
  } else {
    build_dec_in(tgt, decIn);          // D_in = <assistant> R
  }
  std::vector<DecCache> dc;
  Tensor h = forward_dec(decIn, encOut, true, &rng, &dc, &srcValid);
  Tensor y, m, r;
  ln_fwd(h, lnfG, lnfB, y, m, r);
  Tensor logits = logits_of(y);
  // ---- loss + dlogits ----
  Tensor dlogits(B, T, V);
  float loss = 0.f;
  int nValid = 0;
  for (size_t i = 0; i < tgtValid.size(); ++i) if (tgtValid[i]) nValid++;
  float inv = nValid ? 1.f / nValid : 0.f;
  for (int b = 0; b < B; ++b)
    for (int t = 0; t < T; ++t) {
      if (!tgtValid[(size_t)b * T + t]) continue;
      float* row = logits.row(b, t);
      softmax_row(row, V);
      int yid = tgt.at(b, t);
      loss += -std::log(row[yid] + 1e-9f);
      float* drow = dlogits.row(b, t);
      for (int v = 0; v < V; ++v) drow[v] = row[v] * inv;
      drow[yid] -= inv;
    }
  // ---- 反向 ----
  Tensor dY(B, T, d);   // 对最终 LN 输出的梯度
  sgemm(dlogits.d.data(), E->w.d.data(), dY.d.data(), B * T, V, d);   // dY += dlogits·E
  sgemm_tt(dlogits.d.data(), y.d.data(), E->g.d.data(), B * T, V, d); // dE += dlogitsᵀ·y
  colsum_into(dlogits.d.data(), headB->g.d.data(), (size_t)B * T, V);
  Tensor dh, dym, dyr;
  ln_bwd(h, lnfG, lnfB, dY, m, r, dh);
  Tensor dEncOut(B, S, d);   // 供所有解码块累积
  backward_dec(decIn, dh, dc, dEncOut);
  backward_enc(src, dEncOut, ec);
  return nValid ? loss / nValid : 0.f;
}
// ---------- 解码器反向（手写） ----------
void LiteLM::backward_dec(const Ids& decIn, const Tensor& dH,
                           std::vector<DecCache>& cache, Tensor& dEncOut) {
  int B = decIn.b, T = decIn.t, d = cfg.d_model, H = cfg.n_heads, dh = d / H;
  Tensor dx = dH;
  for (int i = (int)cfg.n_dec - 1; i >= 0; --i) {
    DecCache& C = cache[i];
    DecBlock& Bk = dec[i];
    // x3 = x2 + dropF(ffn)
    Tensor dx2 = dx;
    Tensor dffn = dx;
    if (C.dropF.numel() > 1) drop_bwd(dffn, C.dropF);
    Tensor dff1;
    linb_bwd(C.ff1, Bk.W2, Bk.b2, dffn, dff1);
    for (size_t k = 0; k < dff1.d.size(); ++k) dff1.d[k] *= (C.ff1.d[k] > 0.f);
    Tensor dln3;
    linb_bwd(C.ln3, Bk.W1, Bk.b1, dff1, dln3);
    Tensor dx3;
    ln_bwd(C.x2, Bk.ln3G, Bk.ln3B, dln3, C.ln3m, C.ln3r, dx3);
    for (size_t k = 0; k < dx2.d.size(); ++k) dx2.d[k] += dx3.d[k];
    // x2 = x1 + dropC(crossOut)
    Tensor dx1 = dx2;
    Tensor dcout = dx2;
    if (C.dropC.numel() > 1) drop_bwd(dcout, C.dropC);
    Tensor dcross;
    linb_bwd(C.cross, Bk.Co, Bk.bco, dcout, dcross);   // 对合并后的 (B,T,d) 求导
    Tensor dcrossH = split_heads(dcross, H);
    // 交叉注意反向（逐头）
    Tensor dCQh(B * H, T, dh), dCKh(B * H, C.CKh.r, dh), dCVh(B * H, C.CVh.r, dh);
    int S = C.CKh.r;
    float scale = 1.f / std::sqrt((float)dh);
    for (int bh = 0; bh < B * H; ++bh) {
      Tensor dYh(1, T, dh);
      std::memcpy(dYh.d.data(), dcrossH.at(bh), dYh.d.size() * sizeof(float));
      const float* P = C.probs.at(bh);
      const float* V = C.CVh.at(bh);
      const float* K = C.CKh.at(bh);
      const float* Q = C.CQh.at(bh);
      Tensor dP(1, T, S);
      sgemm_bt(dYh.d.data(), V, dP.d.data(), T, dh, S);          // dP = dY·Vᵀ
      Tensor dV(1, S, dh);
      sgemm_tt(P, dYh.d.data(), dV.d.data(), T, S, dh);           // dV = Pᵀ·dY
      // dS = P⊙(dP − rowsum(dP⊙P))
      Tensor dS(1, T, S);
      for (int t = 0; t < T; ++t) {
        float s = 0.f;
        for (int j = 0; j < S; ++j) s += dP.d[(size_t)t * S + j] * P[(size_t)t * S + j];
        for (int j = 0; j < S; ++j)
          dS.d[(size_t)t * S + j] =
              P[(size_t)t * S + j] * (dP.d[(size_t)t * S + j] - s) * scale;
      }
      Tensor dQ(1, T, dh);
      sgemm(dS.d.data(), K, dQ.d.data(), T, S, dh);               // dQ = dS·K
      sgemm_tt(dS.d.data(), Q, dCKh.at(bh), T, S, dh);            // dK += dSᵀ·Q
      std::memcpy(dCQh.at(bh), dQ.d.data(), dQ.d.size() * sizeof(float));
      std::memcpy(dCVh.at(bh), dV.d.data(), dV.d.size() * sizeof(float));
    }
    Tensor dCQ = merge_heads(dCQh, H, B, T, d);
    Tensor dCK = merge_heads(dCKh, H, B, S, d);
    Tensor dCV = merge_heads(dCVh, H, B, S, d);
    Tensor dln2;
    linb_bwd(C.ln2, Bk.Cq, Bk.bcq, dCQ, dln2);
    Tensor dencK, dencV, tmp;
    linb_bwd(C.CK, Bk.Ck, Bk.bck, dCK, dencK);
    linb_bwd(C.CV, Bk.Cv, Bk.bcv, dCV, dencV);
    for (size_t k = 0; k < dEncOut.d.size(); ++k) dEncOut.d[k] += dencK.d[k] + dencV.d[k];
    Tensor dx2_;
    ln_bwd(C.x1, Bk.ln2G, Bk.ln2B, dln2, C.ln2m, C.ln2r, dx2_);
    for (size_t k = 0; k < dx1.d.size(); ++k) dx1.d[k] += dx2_.d[k];
    // x1 = x + dropA(attnOut)
    Tensor dx0 = dx1;
    Tensor daout = dx1;
    if (C.dropA.numel() > 1) drop_bwd(daout, C.dropA);
    Tensor dattn;
    linb_bwd(C.attn, Bk.Wo, Bk.bo, daout, dattn);
    Tensor dattnH = split_heads(dattn, H);
    Tensor dQh(B * H, T, dh), dKh(B * H, T, dh), dVh(B * H, T, dh);
    for (int bh = 0; bh < B * H; ++bh) {
      Tensor qh(1, T, dh), kh(1, T, dh), vh(1, T, dh), dyh, dq, dk, dv;
      std::memcpy(qh.d.data(), C.Qh.at(bh), qh.d.size() * sizeof(float));
      std::memcpy(kh.d.data(), C.Kh.at(bh), kh.d.size() * sizeof(float));
      std::memcpy(vh.d.data(), C.Vh.at(bh), vh.d.size() * sizeof(float));
      Tensor dy(1, T, dh);
      std::memcpy(dy.d.data(), dattnH.at(bh), dy.d.size() * sizeof(float));
      sparse_attn_bwd(qh, kh, vh, dy, cfg.window, cfg.n_global, dq, dk, dv);
      std::memcpy(dQh.at(bh), dq.d.data(), dq.d.size() * sizeof(float));
      std::memcpy(dKh.at(bh), dk.d.data(), dk.d.size() * sizeof(float));
      std::memcpy(dVh.at(bh), dv.d.data(), dv.d.size() * sizeof(float));
    }
    Tensor dQ = merge_heads(dQh, H, B, T, d);
    Tensor dK = merge_heads(dKh, H, B, T, d);
    Tensor dV = merge_heads(dVh, H, B, T, d);
    Tensor dlq, dlk, dlv;
    linb_bwd(C.ln1, Bk.Wq, Bk.bq, dQ, dlq);
    linb_bwd(C.ln1, Bk.Wk, Bk.bk, dK, dlk);
    linb_bwd(C.ln1, Bk.Wv, Bk.bv, dV, dlv);
    Tensor dln1 = dlq;
    for (size_t k = 0; k < dln1.d.size(); ++k) dln1.d[k] += dlk.d[k] + dlv.d[k];
    Tensor dx_;
    ln_bwd(C.xin, Bk.ln1G, Bk.ln1B, dln1, C.ln1m, C.ln1r, dx_);
    for (size_t k = 0; k < dx0.d.size(); ++k) dx0.d[k] += dx_.d[k];
    dx = dx0;
  }
  // 嵌入 + 位置反向（scatter-add）
  for (int b = 0; b < B; ++b)
    for (int t = 0; t < T; ++t) {
      int id = decIn.at(b, t);
      float* drow = dx.row(b, t);
      float* de = E->g.d.data() + (size_t)std::min(id, cfg.vocab - 1) * d;
      float* dp = P->g.d.data() + (size_t)t * d;
      for (int i = 0; i < d; ++i) { de[i] += drow[i]; dp[i] += drow[i]; }
    }
}
// ---------- 编码器反向（手写，线性注意力） ----------
void LiteLM::backward_enc(const Ids& srcIds, const Tensor& dEncOut,
                           std::vector<EncCache>& cache) {
  int B = srcIds.b, S = srcIds.t, d = cfg.d_model, H = cfg.n_heads,
      dh = d / H, m = cfg.feat;
  Tensor dx = dEncOut;
  for (int i = (int)cfg.n_enc - 1; i >= 0; --i) {
    EncCache& C = cache[i];
    EncBlock& Bk = enc[i];
    // xout = x1 + dropF(ffn)
    Tensor dx1 = dx;
    Tensor dffn = dx;
    if (C.dropF.numel() > 1) drop_bwd(dffn, C.dropF);
    Tensor dff1;
    linb_bwd(C.ff1, Bk.W2, Bk.b2, dffn, dff1);
    for (size_t k = 0; k < dff1.d.size(); ++k) dff1.d[k] *= (C.ff1.d[k] > 0.f);
    Tensor dln2;
    linb_bwd(C.ln2, Bk.W1, Bk.b1, dff1, dln2);
    Tensor dx2;
    ln_bwd(C.x1, Bk.ln2G, Bk.ln2B, dln2, C.ln2m, C.ln2r, dx2);
    for (size_t k = 0; k < dx1.d.size(); ++k) dx1.d[k] += dx2.d[k];
    // x1 = x + dropA(attnOut)
    Tensor dx0 = dx1;
    Tensor daout = dx1;
    if (C.dropA.numel() > 1) drop_bwd(daout, C.dropA);
    Tensor dattn;
    linb_bwd(C.attn, Bk.Wo, Bk.bo, daout, dattn);
    Tensor dattnH = split_heads(dattn, H);
    // ---- 线性注意力反向 ----
    Tensor dQh(B * H, S, dh), dKh(B * H, S, dh), dVh(B * H, S, dh);
    for (int bh = 0; bh < B * H; ++bh) {
      const float* Wf = Bk.feat.data() + (size_t)(bh % H) * m * dh;
      Tensor dY(1, S, dh);
      std::memcpy(dY.d.data(), dattnH.at(bh), dY.d.size() * sizeof(float));
      const float* phiQ = C.phiQ.at(bh);
      const float* phiK = C.phiK.at(bh);
      const float* Sn = C.S.at(bh);
      const float* z = C.z.at(bh);
      const float* num = C.num.at(bh);
      // dnum = dY/den ; dden = −(dY·num)/den²
      Tensor dnum(1, S, dh);
      Tensor dden(1, S, 1);
      for (int s = 0; s < S; ++s) {
        float den = C.den.at(bh)[s], inv = 1.f / den;
        for (int dd = 0; dd < dh; ++dd)
          dnum.d[(size_t)s * dh + dd] = dY.d[(size_t)s * dh + dd] * inv;
        float dot = 0.f;
        for (int dd = 0; dd < dh; ++dd)
          dot += dY.d[(size_t)s * dh + dd] * num[(size_t)s * dh + dd];
        dden.d[s] = -dot / (den * den);
      }
      // dPhiQ = dnum·Sᵀ + dden·zᵀ
      Tensor dPhiQ(1, S, m);
      sgemm_bt(dnum.d.data(), Sn, dPhiQ.d.data(), S, dh, m);
      for (int s = 0; s < S; ++s)
        for (int a = 0; a < m; ++a) dPhiQ.d[(size_t)s * m + a] += dden.d[s] * z[a];
      // dS = Φqᵀ·dnum ; dz = Φqᵀ·dden
      Tensor dS(1, m, dh);
      sgemm_tt(phiQ, dnum.d.data(), dS.d.data(), S, m, dh);
      Tensor dz(1, 1, m);
      for (int s = 0; s < S; ++s)
        for (int a = 0; a < m; ++a)
          dz.d[a] += dden.d[s] * phiQ[(size_t)s * m + a];
      // dPhiK = V·dSᵀ + dz ；dV = Φk·dS
      Tensor dPhiK(1, S, m);
      Tensor Vh(1, S, dh);
      std::memcpy(Vh.d.data(), C.Vh.at(bh), Vh.d.size() * sizeof(float));
      sgemm_bt(Vh.d.data(), dS.d.data(), dPhiK.d.data(), S, dh, m);
      for (int s = 0; s < S; ++s)
        for (int a = 0; a < m; ++a) dPhiK.d[(size_t)s * m + a] += dz.d[a];
      Tensor dV(1, S, dh);
      sgemm(phiK, dS.d.data(), dV.d.data(), S, m, dh);
      // φ 反向 → dQ、dK
      Tensor Qh(1, S, dh), Kh(1, S, dh), dQ1, dK1;
      std::memcpy(Qh.d.data(), C.Qh.at(bh), Qh.d.size() * sizeof(float));
      std::memcpy(Kh.d.data(), C.Kh.at(bh), Kh.d.size() * sizeof(float));
      Tensor phiQt(1, S, m), phiKt(1, S, m);
      std::memcpy(phiQt.d.data(), phiQ, phiQt.d.size() * sizeof(float));
      std::memcpy(phiKt.d.data(), phiK, phiKt.d.size() * sizeof(float));
      phi_backward(dPhiQ, phiQt, Wf, Qh, dQ1);
      phi_backward(dPhiK, phiKt, Wf, Kh, dK1);
      std::memcpy(dQh.at(bh), dQ1.d.data(), dQ1.d.size() * sizeof(float));
      std::memcpy(dKh.at(bh), dK1.d.data(), dK1.d.size() * sizeof(float));
      std::memcpy(dVh.at(bh), dV.d.data(), dV.d.size() * sizeof(float));
    }
    Tensor dQ = merge_heads(dQh, H, B, S, d);
    Tensor dK = merge_heads(dKh, H, B, S, d);
    Tensor dV = merge_heads(dVh, H, B, S, d);
    Tensor dlq, dlk, dlv;
    linb_bwd(C.ln1, Bk.Wq, Bk.bq, dQ, dlq);
    linb_bwd(C.ln1, Bk.Wk, Bk.bk, dK, dlk);
    linb_bwd(C.ln1, Bk.Wv, Bk.bv, dV, dlv);
    Tensor dln1 = dlq;
    for (size_t k = 0; k < dln1.d.size(); ++k) dln1.d[k] += dlk.d[k] + dlv.d[k];
    Tensor dx_;
    ln_bwd(C.xin, Bk.ln1G, Bk.ln1B, dln1, C.ln1m, C.ln1r, dx_);
    for (size_t k = 0; k < dx0.d.size(); ++k) dx0.d[k] += dx_.d[k];
    dx = dx0;
  }
  // 嵌入 + 位置反向
  for (int b = 0; b < B; ++b)
    for (int s = 0; s < S; ++s) {
      if (srcIds.at(b, s) == TOK_PAD) continue;
      int id = srcIds.at(b, s);
      float* drow = dx.row(b, s);
      float* de = E->g.d.data() + (size_t)id * d;
      float* dp = P->g.d.data() + (size_t)s * d;
      for (int i = 0; i < d; ++i) { de[i] += drow[i]; dp[i] += drow[i]; }
    }
}
}  // namespace litelm
