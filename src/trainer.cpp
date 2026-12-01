#include "litelt/trainer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>

#include "litelt/ops.h"
#include "litelt/infer.h"
#include "litelt/weight_io.h"

namespace litelt {

void AdamW::step(ParamRegistry& reg, float lr) {
  ++t;
  float b1t = 1.f - std::pow(beta1, (float)t);
  float b2t = 1.f - std::pow(beta2, (float)t);
  for (auto& p : reg.ps) {
    float* w = p->w.d.data(), *g = p->g.d.data(),
          * m = p->m.d.data(), * v = p->v.d.data();
    size_t n = p->numel();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long long i = 0; i < (long long)n; ++i) {
      float gi = g[i];
      m[i] = beta1 * m[i] + (1 - beta1) * gi;
      v[i] = beta2 * v[i] + (1 - beta2) * gi * gi;
      float mh = m[i] / b1t, vh = v[i] / b2t;
      w[i] -= lr * (mh / (std::sqrt(vh) + eps) + wd * w[i]);
    }
  }
}

float LRSched::next() {
  ++step_;
  float v;
  if (step_ <= warmup) v = base * step_ / std::max(1, warmup);
  else {
    float p = (float)(step_ - warmup) / std::max(1, total - warmup);
    float c = 0.5f * (1.f + std::cos(3.14159265f * p));
    v = min_lr + (base - min_lr) * c;
  }
  cur = v;
  return v;
}

Trainer::Trainer(LiteLT* m, std::vector<std::vector<int>> samples, bool nar)
    : m_(m), nar_(nar) {
  std::shuffle(samples.begin(), samples.end(), std::mt19937(7));
  size_t nval = samples.size() / 10;
  val_.assign(samples.begin(), samples.begin() + nval);
  train_.assign(samples.begin() + nval, samples.end());
}

void Trainer::make_batch(const std::vector<int>& idxs, Ids& src, Ids& tgt) {
  int B = (int)idxs.size(), T = 0;
  for (int i : idxs) T = std::max(T, (int)train_[i].size() + 1);
  src = Ids(B, T); tgt = Ids(B, T);
  for (int b = 0; b < B; ++b) {
    auto& s = train_[idxs[b]];
    for (size_t t = 0; t < s.size(); ++t) {
      src.at(b, (int)t) = s[t];
      tgt.at(b, (int)t) = s[t];
    }
    tgt.at(b, (int)s.size()) = TOK_EOS;
    for (int t = (int)s.size() + 1; t < T; ++t) {
      src.at(b, t) = TOK_PAD; tgt.at(b, t) = TOK_PAD;
    }
  }
}

void Trainer::run(int epochs, int batch, float lr, int warmup, int totalSteps,
                   int logEvery, const std::string& outPath) {
  RNG rng(123);
  AdamW opt; LRSched sched{lr, 1e-6f, warmup, totalSteps};
  int B = std::min(batch, (int)train_.size());
  std::vector<int> order(train_.size());
  std::iota(order.begin(), order.end(), 0);
  int step = 0;
  long nClipped = 0, nSteps = 0;
  float gnSum = 0.f, gnMax = 0.f;
  for (int ep = 0; ep < epochs && step < totalSteps; ++ep) {
    std::shuffle(order.begin(), order.end(), std::mt19937(ep + 1));
    float epLoss = 0.f; int nb = 0;
    for (size_t i = 0; i + B <= order.size() && step < totalSteps; i += B) {
      Ids src, tgt;
      make_batch(std::vector<int>(order.begin() + i, order.begin() + i + B), src, tgt);
      m_->reg.zero_grad();
      float loss = m_->train_batch(src, tgt, nar_, rng);
      // 全局梯度裁剪（clip_norm 为诊断旋钮，默认 1.0）
      double gn2 = 0.0;
      for (auto& p : m_->reg.ps)
        for (float g : p->g.d) gn2 += (double)g * g;
      float gn = (float)std::sqrt(gn2);
      bool clipped = gn > clip_norm;
      if (clipped) {
        float sc = clip_norm / gn;
        for (auto& p : m_->reg.ps)
          for (float& g : p->g.d) g *= sc;
      }
      float curLr = sched.next();
      opt.step(m_->reg, curLr);
      epLoss += loss; ++nb; ++step;
      gnSum += gn; gnMax = std::max(gnMax, gn); ++nSteps;
      if (clipped) ++nClipped;
      if (step % logEvery == 0)
        std::printf("epoch %d step %d/%d loss %.4f lr %.2e | grad_norm %.3f%s\n",
                    ep, step, totalSteps, loss, curLr, gn, clipped ? " [clipped]" : "");
    }
    std::printf("== epoch %d done, avg loss %.4f ==\n", ep, nb ? epLoss / nb : 0.f);
  }
  std::printf("== grad stats: mean %.3f  max %.3f  clipped %ld/%ld (%.1f%%) ==\n",
              nSteps ? gnSum / nSteps : 0.f, gnMax, nClipped, nSteps,
              nSteps ? 100.0 * nClipped / nSteps : 0.0);
  WeightIO::save(*m_, outPath);
  std::printf("saved %s  |  params: %zu\n", outPath.c_str(), m_->params());
}

// 留出集贪心解码评测：判定标准不是 loss，而是生成结果能否逐 token 复现输入
void Trainer::evaluate(int maxSamples, float* exactMatch, float* tokenAcc) {
  int n = std::min<int>(maxSamples, (int)val_.size());
  int exact = 0, tokOk = 0, tokTot = 0;
  const int L = m_->cfg.max_len;
  for (int i = 0; i < n; ++i) {
    const auto& s = val_[i];
    Ids src(1, L);
    for (int t = 0; t < L; ++t) src.at(0, t) = TOK_PAD;
    for (size_t t = 0; t < s.size() && t < (size_t)L; ++t) src.at(0, (int)t) = s[t];
    Inferer inf(*m_);
    inf.begin(src);
    bool same = true;
    // NAR 模型必须用 Mask-Predict 解码评测；用 AR 解码测 NAR 模型没有意义
    std::vector<int> out = nar_
        ? inf.generate_nar((int)s.size() + 1, m_->cfg.nar_rounds)
        : inf.generate_ar(L);
    // AR 的输出以 BOS 开头，内容从下标 1 开始；NAR 的输出从下标 0 开始
    const int off = nar_ ? 0 : 1;
    for (size_t t = 0; t < s.size(); ++t) {
      int got = (t + off < out.size()) ? out[t + off] : TOK_PAD;
      if (got == s[t]) ++tokOk; else same = false;
      ++tokTot;
    }
    if (nar_) {
      // 内容之后必须紧跟 EOS，长度也必须是 |s|+1
      if (out.size() != s.size() + 1 || out.back() != TOK_EOS) same = false;
    } else {
      // generate_ar 返回 [BOS, 内容..., EOS]，正确长度是 |s|+2
      if ((int)out.size() != (int)s.size() + 2) same = false;
    }
    if (same) ++exact;
  }
  *exactMatch = n ? (float)exact / n : 0.f;
  *tokenAcc = tokTot ? (float)tokOk / tokTot : 0.f;
}

}  // namespace litelt
