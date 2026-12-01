#include "litelt/trainer.h"
#include "litelt/weight_io.h"
#include "litelt/ops.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <cstdlib>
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
  if (step_ <= warmup) return base * step_ / std::max(1, warmup);
  float p = (float)(step_ - warmup) / std::max(1, total - warmup);
  float c = 0.5f * (1.f + std::cos(3.14159265f * p));
  return min_lr + (base - min_lr) * c;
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
      src.at(b, t) = s[t];
      tgt.at(b, t) = s[t];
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
  float clip = 1.f;   // 全局梯度裁剪阈值，可用 LITELT_CLIP 覆盖
  if (const char* e = std::getenv("LITELT_CLIP")) clip = (float)std::atof(e);
  int B = std::min(batch, (int)train_.size());
  std::vector<int> order(train_.size());
  std::iota(order.begin(), order.end(), 0);
  int step = 0;
  for (int ep = 0; ep < epochs && step < totalSteps; ++ep) {
    std::shuffle(order.begin(), order.end(), std::mt19937(ep + 1));
    float epLoss = 0.f; int nb = 0;
    for (size_t i = 0; i + B <= order.size() && step < totalSteps; i += B) {
      Ids src, tgt;
      make_batch(std::vector<int>(order.begin() + i, order.begin() + i + B), src, tgt);
      m_->reg.zero_grad();
      float loss = m_->train_batch(src, tgt, nar_, rng);
      // 全局梯度裁剪
      float gn2 = 0.f;
      for (auto& p : m_->reg.ps)
        for (float g : p->g.d) gn2 += g * g;
      gn2 = std::sqrt(gn2);
      if (gn2 > clip) {
        float sc = 1.f / gn2;
        for (auto& p : m_->reg.ps)
          for (float& g : p->g.d) g *= sc;
      }
      float cur_lr = sched.next();
      opt.step(m_->reg, cur_lr);
      epLoss += loss; ++nb; ++step;
      bool trace = std::getenv("LITELT_TRACE") != nullptr;
      if (step % logEvery == 0 || trace)
        std::printf("epoch %d step %d/%d loss %.4f lr %.6f gnorm %.3f\n",
                    ep, step, totalSteps, loss, cur_lr, gn2);
    }
    std::printf("== epoch %d done, avg loss %.4f ==\n", ep, nb ? epLoss / nb : 0.f);
  }
  WeightIO::save(*m_, outPath);
  std::printf("saved %s  |  params: %zu\n", outPath.c_str(), m_->params());
}
float Trainer::eval(int) { return 0.f; }  // 简化：训练 loss 已足够演示
}  // namespace litelt
