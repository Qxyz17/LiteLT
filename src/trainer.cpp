#include "litelm/trainer.h"
#include "litelm/weight_io.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
namespace litelm {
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
  if (constant) return base;           // 短程试跑：warmup 后恒定，不做 cosine
  if (step_ >= total) return min_lr;   // 到总步数后钉在 min_lr，避免 cosine 越界回弹
  float p = (float)(step_ - warmup) / std::max(1, total - warmup);
  p = std::min(1.f, std::max(0.f, p));
  float c = 0.5f * (1.f + std::cos(3.14159265f * p));
  return min_lr + (base - min_lr) * c;
}
std::vector<int> encode_user(const std::vector<uint8_t>& u) {
  std::vector<int> v;
  v.reserve(u.size() + 2);
  v.push_back(TOK_USER);
  if (u.size() <= 200) {
    for (uint8_t c : u) v.push_back(c);
  } else {   // 长话留头 60 + 尾 140：诉求通常在末尾
    for (int i = 0; i < 60; ++i) v.push_back(u[i]);
    v.push_back('\n');
    for (size_t i = u.size() - 140; i < u.size(); ++i) v.push_back(u[i]);
  }
  return v;
}
std::vector<int> encode_reply(const std::vector<uint8_t>& r) {
  std::vector<int> v;
  v.reserve(r.size() + 1);
  for (uint8_t c : r) v.push_back(c);
  v.push_back(TOK_EOS);
  return v;
}
GreedyResult greedy_decode(Inferer& inf, const Ids& src, int maxTokens) {
  Ids one(1, src.t);
  for (int t = 0; t < src.t; ++t) one.at(0, t) = src.at(0, t);
  inf.begin(one);
  GreedyResult r;
  int tok = TOK_ASST;
  int limit = std::min(maxTokens, inf.max_len() - 1);
  for (int t = 0; t <= limit; ++t) {
    const float* lg = inf.step(t, tok);
    int best = 0;
    for (int v = 1; v < inf.vocab(); ++v)
      if (lg[v] > lg[best]) best = v;
    if (best == TOK_EOS) { r.hit_eos = true; break; }
    r.ids.push_back(best);
    tok = best;
  }
  return r;
}
Trainer::Trainer(LiteLM* m, std::vector<DlgSample> samples, bool nar)
    : m_(m), nar_(nar) {
  std::mt19937 g(7);
  std::shuffle(samples.begin(), samples.end(), g);
  size_t nval = std::max<size_t>(1, samples.size() / 20);
  val_.assign(samples.begin(), samples.begin() + nval);
  train_.assign(samples.begin() + nval, samples.end());
  order_.resize(train_.size());
  std::iota(order_.begin(), order_.end(), 0);
}
void Trainer::make_batch(const std::vector<DlgSample>& pool,
                         const std::vector<int>& idxs, Ids& src, Ids& tgt) {
  int B = (int)idxs.size(), SU = 0, ST = 0;
  std::vector<std::vector<int>> us(B), rs(B);
  for (int b = 0; b < B; ++b) {
    us[b] = encode_user(pool[idxs[b]].user);
    rs[b] = encode_reply(pool[idxs[b]].reply);
    SU = std::max(SU, (int)us[b].size());
    ST = std::max(ST, (int)rs[b].size());
  }
  src = Ids(B, SU); tgt = Ids(B, ST);
  std::fill(src.v.begin(), src.v.end(), TOK_PAD);
  std::fill(tgt.v.begin(), tgt.v.end(), TOK_PAD);
  for (int b = 0; b < B; ++b) {
    for (size_t t = 0; t < us[b].size(); ++t) src.at(b, (int)t) = us[b][t];
    for (size_t t = 0; t < rs[b].size(); ++t) tgt.at(b, (int)t) = rs[b][t];
  }
}
void Trainer::run(int batch, float lr, int warmup, long long totalTokens,
                  int logEvery, const std::string& outPath, long long ckptEvery,
                  const std::string& ckptPrefix, bool constLr) {
  RNG rng(123);
  AdamW opt;
  double avgTok = 0;
  for (auto& s : train_) avgTok += 2.0 + s.user.size() + s.reply.size();
  avgTok /= std::max<size_t>(1, train_.size());
  int totalSteps = (int)std::max<long long>(1, totalTokens / std::max(1.0, avgTok * batch));
  LRSched sched{lr, 1e-6f, warmup, totalSteps, 0, constLr};
  float clip = 1.f;
  if (const char* e = std::getenv("LITELM_CLIP")) clip = (float)std::atof(e);
  bool trace = std::getenv("LITELM_TRACE") != nullptr;
  int B = std::min<int>(batch, (int)train_.size());
  long long nextCkpt = ckptEvery > 0 ? ckptEvery : (long long)4e18;
  std::printf("train=%zu val=%zu  avg %.1f tok/sample  est steps=%d  batch=%d  "
              "sched=%s\n",
              train_.size(), val_.size(), avgTok, totalSteps, B,
              constLr ? "constant-lr" : "warmup+cosine");
  int ep = 0;
  int step = 0;
  auto tStart = std::chrono::steady_clock::now();
  while (tokens_ < totalTokens) {
    std::mt19937 g(ep + 1);
    std::shuffle(order_.begin(), order_.end(), g);
    const int CH = 512;   // 分块内按长度排序，压缩 padding
    for (size_t c0 = 0; c0 < order_.size(); c0 += CH) {
      size_t c1 = std::min(order_.size(), c0 + CH);
      std::sort(order_.begin() + c0, order_.begin() + c1, [&](int a, int b) {
        return train_[a].user.size() + train_[a].reply.size() <
               train_[b].user.size() + train_[b].reply.size();
      });
    }
    for (size_t i = 0; i + B <= order_.size() && tokens_ < totalTokens; i += B) {
      std::vector<int> idx(order_.begin() + i, order_.begin() + i + B);
      Ids src, tgt;
      make_batch(train_, idx, src, tgt);
      m_->reg.zero_grad();
      float loss = m_->train_batch(src, tgt, nar_, rng);
      for (int b : idx)
        tokens_ += 3 + (long long)train_[b].user.size() + train_[b].reply.size();
      float gn2 = 0.f;
      for (auto& p : m_->reg.ps)
        for (float g : p->g.d) gn2 += g * g;
      gn2 = std::sqrt(gn2);
      if (gn2 > clip) {
        float sc = clip / (gn2 + 1e-12f);
        for (auto& p : m_->reg.ps)
          for (float& g : p->g.d) g *= sc;
      }
      float cur_lr = sched.next();
      opt.step(m_->reg, cur_lr);
      ++step;
      if (step % logEvery == 0 || trace) {
        double el = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - tStart).count();
        std::printf("step %d tok %.2fM loss %.4f lr %.3e gnorm %.2f  [%.1fs %.3fs/step]\n",
                    step, tokens_ / 1e6, loss, cur_lr, gn2, el, el / step);
      }
      if (tokens_ >= nextCkpt) {
        char p[512];
        std::snprintf(p, sizeof p, "%s.t%.2fM.litelt", ckptPrefix.c_str(),
                      tokens_ / 1e6);   // 带小数：0.25M 不再被写成 t0M
        bool ok = WeightIO::save(*m_, p);
        if (!ok) {
          std::fprintf(stderr, "FATAL: checkpoint save failed: %s\n", p);
          std::exit(1);                 // 写盘失败不许静默继续
        }
        std::printf("ckpt -> %s\n", p);
        nextCkpt += ckptEvery > 0 ? ckptEvery : (long long)4e18;
      }
      std::fflush(stdout);
    }
    std::printf("== epoch %d done, tokens %.2fM ==\n", ep, tokens_ / 1e6);
    ++ep;
  }
  if (!WeightIO::save(*m_, outPath)) {
    std::fprintf(stderr, "FATAL: model save failed: %s\n", outPath.c_str());
    std::exit(1);
  }
  double el = std::chrono::duration<double>(
                  std::chrono::steady_clock::now() - tStart).count();
  std::printf("saved %s  |  params: %zu  |  %d steps in %.1fs (%.3f s/step, %.1f tok/s)\n",
              outPath.c_str(), m_->params(), step, el, step ? el / step : 0.0,
              el > 0 ? tokens_ / el : 0.0);
}
float Trainer::eval_loss(int batch, int maxBatches) {
  RNG rng(999);
  int B = std::min<int>(batch, (int)val_.size());
  double tot = 0;
  int nb = 0;
  float savedDrop = m_->cfg.dropout;
  m_->cfg.dropout = 0.f;      // val loss 不能带 dropout 噪声
  std::vector<int> idx(B);
  for (int s = 0; s < maxBatches && (size_t)(s * B + B) <= val_.size(); ++s) {
    for (int b = 0; b < B; ++b) idx[b] = s * B + b;
    Ids src, tgt;
    make_batch(val_, idx, src, tgt);
    m_->reg.zero_grad();
    tot += m_->train_batch(src, tgt, nar_, rng);
    ++nb;
  }
  m_->cfg.dropout = savedDrop;
  m_->reg.zero_grad();
  return nb ? (float)(tot / nb) : 0.f;
}
}  // namespace litelm
