#include "litelt/infer.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "litelt/ops.h"

namespace litelt {

Inferer::Inferer(LiteLT& m) : m_(m) {}

void Inferer::begin(const Ids& src) {
  int B = src.b, S = src.t, d = m_.cfg.d_model, H = m_.cfg.n_heads,
      dh = d / H, L = m_.cfg.max_len;
  S_ = S;
  srcValid_.resize((size_t)B * S);
  for (size_t i = 0; i < srcValid_.size(); ++i) srcValid_[i] = src.v[i] != TOK_PAD;
  encOut_ = m_.encode(src);

  // 预计算每层交叉 K/V（逐头）
  cK_.clear(); cV_.clear(); self_.assign(m_.cfg.n_dec, SelfKV{});
  for (int i = 0; i < m_.cfg.n_dec; ++i) {
    Tensor CK, CV;
    // 复用模型的 linb（这里直接手写乘法）
    CK = Tensor(B, S, d); CV = Tensor(B, S, d);
    for (int b = 0; b < B; ++b) {
      sgemm(encOut_.at(b), m_.dec[i].Ck->w.d.data(), CK.at(b), S, d, d);
      sgemm(encOut_.at(b), m_.dec[i].Cv->w.d.data(), CV.at(b), S, d, d);
    }
    add_row_bias(CK.d.data(), m_.dec[i].bck->w.d.data(), (size_t)B * S, d);
    add_row_bias(CV.d.data(), m_.dec[i].bcv->w.d.data(), (size_t)B * S, d);
    cK_.push_back(split_heads(CK, H));
    cV_.push_back(split_heads(CV, H));
    self_[i].k = Tensor(H, L, dh); self_[i].v = Tensor(H, L, dh);
    self_[i].len = 0;
  }
}

const float* Inferer::step(int pos, int token) {
  int d = m_.cfg.d_model, H = m_.cfg.n_heads, dh = d / H, V = m_.cfg.vocab;
  Tensor x(1, 1, d);
  std::memcpy(x.d.data(), m_.E->w.d.data() + (size_t)token * d, d * sizeof(float));
  for (int i = 0; i < d; ++i) x.d[i] += m_.P->w.d[(size_t)pos * d + i];

  for (int i = 0; i < m_.cfg.n_dec; ++i) {
    auto& Bk = m_.dec[i];
    // LN1
    Tensor l1(1, 1, d);
    float mu = 0.f;
    for (int j = 0; j < d; ++j) mu += x.d[j];
    mu /= d;
    float var = 0.f;
    for (int j = 0; j < d; ++j) var += (x.d[j] - mu) * (x.d[j] - mu);
    float rs = 1.f / std::sqrt(var / d + 1e-5f);
    for (int j = 0; j < d; ++j)
      l1.d[j] = (x.d[j] - mu) * rs * Bk.ln1G->w.d[j] + Bk.ln1B->w.d[j];

    // q, k, v
    Tensor q(1, 1, d), k(1, 1, d), vv(1, 1, d);
    sgemm(l1.d.data(), Bk.Wq->w.d.data(), q.d.data(), 1, d, d);
    sgemm(l1.d.data(), Bk.Wk->w.d.data(), k.d.data(), 1, d, d);
    sgemm(l1.d.data(), Bk.Wv->w.d.data(), vv.d.data(), 1, d, d);
    for (int j = 0; j < d; ++j) { q.d[j] += Bk.bq->w.d[j]; k.d[j] += Bk.bk->w.d[j];
                                 vv.d[j] += Bk.bv->w.d[j]; }

    // 写入 KV 缓存
    SelfKV& sc = self_[i];
    for (int h = 0; h < H; ++h) {
      std::memcpy(sc.k.at(h) + (size_t)pos * dh, k.d.data() + h * dh, dh * 4);
      std::memcpy(sc.v.at(h) + (size_t)pos * dh, vv.d.data() + h * dh, dh * 4);
    }
    sc.len = pos + 1;

    // 稀疏因果自注意（查缓存）
    Tensor attn(1, 1, d);  // 零
    float scale = 1.f / std::sqrt((float)dh);
    for (int h = 0; h < H; ++h) {
      const float* qh = q.d.data() + h * dh;
      std::vector<int> js;
      for (int j = 0; j <= pos; ++j)
        if (j < m_.cfg.n_global || j >= pos - m_.cfg.window || j == pos) js.push_back(j);
      std::vector<float> s(js.size());
      float mx = -1e30f;
      for (size_t t = 0; t < js.size(); ++t) {
        s[t] = dotf(qh, sc.k.at(h) + (size_t)js[t] * dh, dh) * scale;
        mx = std::max(mx, s[t]);
      }
      float sum = 0.f;
      for (auto& sv : s) { sv = std::exp(sv - mx); sum += sv; }
      float* out = attn.d.data() + h * dh;
      for (size_t t = 0; t < js.size(); ++t) {
        float p = s[t] / sum;
        const float* vrow = sc.v.at(h) + (size_t)js[t] * dh;
        for (int j = 0; j < dh; ++j) out[j] += p * vrow[j];
      }
    }
    Tensor aout(1, 1, d);
    sgemm(attn.d.data(), Bk.Wo->w.d.data(), aout.d.data(), 1, d, d);
    for (int j = 0; j < d; ++j) aout.d[j] += Bk.bo->w.d[j];
    Tensor x1 = x;
    for (int j = 0; j < d; ++j) x1.d[j] += aout.d[j];

    // 交叉注意（与预计算 K/V）
    Tensor l2(1, 1, d);
    mu = 0.f;
    for (int j = 0; j < d; ++j) mu += x1.d[j];
    mu /= d; var = 0.f;
    for (int j = 0; j < d; ++j) var += (x1.d[j] - mu) * (x1.d[j] - mu);
    rs = 1.f / std::sqrt(var / d + 1e-5f);
    for (int j = 0; j < d; ++j)
      l2.d[j] = (x1.d[j] - mu) * rs * Bk.ln2G->w.d[j] + Bk.ln2B->w.d[j];
    Tensor cq(1, 1, d);
    sgemm(l2.d.data(), Bk.Cq->w.d.data(), cq.d.data(), 1, d, d);
    for (int j = 0; j < d; ++j) cq.d[j] += Bk.bcq->w.d[j];
    Tensor cross(1, 1, d);
    for (int h = 0; h < H; ++h) {
      const float* qh = cq.d.data() + h * dh;
      std::vector<float> s(S_);
      float mx = -1e30f;
      int b = 0;
      for (int s2 = 0; s2 < S_; ++s2) {
        if (!srcValid_[(size_t)b * S_ + s2]) { s[s2] = -1e30f; continue; }
        s[s2] = dotf(qh, cK_[i].at(h) + (size_t)s2 * dh, dh) * scale;
        mx = std::max(mx, s[s2]);
      }
      float sum = 0.f;
      for (auto& sv : s) { sv = std::exp(sv - mx); sum += sv; }
      float* out = cross.d.data() + h * dh;
      for (int s2 = 0; s2 < S_; ++s2) {
        float p = s[s2] / sum;
        const float* vrow = cV_[i].at(h) + (size_t)s2 * dh;
        for (int j = 0; j < dh; ++j) out[j] += p * vrow[j];
      }
    }
    Tensor cout(1, 1, d);
    sgemm(cross.d.data(), Bk.Co->w.d.data(), cout.d.data(), 1, d, d);
    for (int j = 0; j < d; ++j) cout.d[j] += Bk.bco->w.d[j];
    Tensor x2 = x1;
    for (int j = 0; j < d; ++j) x2.d[j] += cout.d[j];

    // FFN
    Tensor l3(1, 1, d);
    mu = 0.f;
    for (int j = 0; j < d; ++j) mu += x2.d[j];
    mu /= d; var = 0.f;
    for (int j = 0; j < d; ++j) var += (x2.d[j] - mu) * (x2.d[j] - mu);
    rs = 1.f / std::sqrt(var / d + 1e-5f);
    for (int j = 0; j < d; ++j)
      l3.d[j] = (x2.d[j] - mu) * rs * Bk.ln3G->w.d[j] + Bk.ln3B->w.d[j];
    Tensor f1(1, 1, m_.cfg.d_ff), ffn(1, 1, d);
    sgemm(l3.d.data(), Bk.W1->w.d.data(), f1.d.data(), 1, d, m_.cfg.d_ff);
    for (int j = 0; j < m_.cfg.d_ff; ++j) f1.d[j] = std::max(0.f, f1.d[j] + Bk.b1->w.d[j]);
    sgemm(f1.d.data(), Bk.W2->w.d.data(), ffn.d.data(), 1, m_.cfg.d_ff, d);
    for (int j = 0; j < d; ++j) ffn.d[j] += Bk.b2->w.d[j];
    for (int j = 0; j < d; ++j) x.d[j] = x2.d[j] + ffn.d[j];
  }

  // 最终 LN + logits
  float mu = 0.f;
  for (int j = 0; j < d; ++j) mu += x.d[j];
  mu /= d;
  float var = 0.f;
  for (int j = 0; j < d; ++j) var += (x.d[j] - mu) * (x.d[j] - mu);
  float rs = 1.f / std::sqrt(var / d + 1e-5f);
  logits_.resize(V);
  for (int j = 0; j < d; ++j)
    x.d[j] = (x.d[j] - mu) * rs * m_.lnfG->w.d[j] + m_.lnfB->w.d[j];
  std::fill(logits_.begin(), logits_.end(), 0.f);
  for (int v = 0; v < V; ++v) {
    const float* erow = m_.E->w.d.data() + (size_t)v * d;
    logits_[v] = dotf(x.d.data(), erow, d) + m_.headB->w.d[v];
  }
  return logits_.data();
}

std::vector<int> Inferer::generate_ar(int maxTokens, int eos) {
  std::vector<int> seq{TOK_BOS};
  for (int t = 1; t <= maxTokens; ++t) {
    const float* lg = step(t - 1, seq.back());
    int best = 0;
    for (int v = 1; v < m_.cfg.vocab; ++v) if (lg[v] > lg[best]) best = v;
    seq.push_back(best);
    if (best == eos) break;
  }
  return seq;
}

std::vector<int> Inferer::generate_nar(int length, int rounds) {
  // Mask-Predict：初始全 <mask>，逐轮并行预测、再掩低置信位
  Ids decIn(1, length);
  std::fill(decIn.v.begin(), decIn.v.end(), TOK_MASK);
  std::vector<float> conf((size_t)length, -1.f);
  for (int r = 0; r < rounds; ++r) {
    // 必须把源端 PAD 掩码传进去，否则交叉注意力会去看 PAD，与训练分布不一致
    Tensor lg = m_.decode_parallel(encOut_, decIn, &srcValid_);
    // 并行 argmax，未确定位置采纳预测
    for (int t = 0; t < length; ++t) {
      if (decIn.at(0, t) != TOK_MASK && r > 0) continue;
      const float* row = lg.row(0, t);
      int best = 0;
      for (int v = 1; v < m_.cfg.vocab; ++v) if (row[v] > row[best]) best = v;
      softmax_row(const_cast<float*>(row), m_.cfg.vocab);
      decIn.at(0, t) = best;
      conf[t] = row[best];
    }
    if (r + 1 < rounds) {
      // 掩掉置信度最低的一部分，留给下一轮
      int nMask = length / rounds;
      std::vector<int> idx(length);
      for (int i = 0; i < length; ++i) idx[i] = i;
      std::sort(idx.begin(), idx.end(),
                [&](int a, int b) { return conf[a] < conf[b]; });
      for (int i = 0; i < nMask && i < (int)idx.size(); ++i)
        decIn.at(0, idx[i]) = TOK_MASK;
    }
  }
  return decIn.v;
}

}  // namespace litelt
