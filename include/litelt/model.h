#pragma once
#include "param.h"

namespace litelt {

struct Config {
  int vocab = 32, d_model = 64, max_len = 64, n_heads = 2, d_ff = 128;
  int n_enc = 2, n_dec = 2;
  int window = 16, n_global = 2, feat = 32;   // 稀疏窗口 / 全局token / FAVOR+ 特征数
  float dropout = 0.1f, mask_ratio = 0.5f;
  int nar_rounds = 2;
  uint64_t seed = 42;
};

enum : int { TOK_PAD = 0, TOK_UNK = 1, TOK_BOS = 2, TOK_EOS = 3, TOK_MASK = 4 };

// ---- 训练缓存（前向存，反向用）----
struct EncCache {
  Tensor xin, ln1, Q, K, V, Qh, Kh, Vh, phiQ, phiK, S, z, num, den,
      attnH, attn, attnOut, dropA, x1, ln2, ff1, ffn, dropF, out;
  Tensor ln1m, ln1r, ln2m, ln2r;
};

struct DecCache {
  Tensor xin, ln1, Q, K, V, Qh, Kh, Vh, attnH, attn, attnOut, dropA, x1,
      ln2, CQ, CQh, CKh, CVh, probs, crossH, cross, crossOut, dropC, x2,
      ln3, ff1, ffn, dropF, out;
  Tensor ln1m, ln1r, ln2m, ln2r, ln3m, ln3r;
  Tensor CK, CV;             // 交叉注意力的 enc 侧 K/V（B,S,d）
};

class LiteLT {
 public:
  Config cfg;
  ParamRegistry reg;
  Param *E = nullptr, *P = nullptr, *lnfG = nullptr, *lnfB = nullptr,
        *headB = nullptr;

  struct EncBlock {
    Param *ln1G, *ln1B, *Wq, *bq, *Wk, *bk, *Wv, *bv, *Wo, *bo;
    Param *ln2G, *ln2B, *W1, *b1, *W2, *b2;
    std::vector<float> feat;  // H × feat × dh —— 固定 FAVOR+ 随机特征
  };
  struct DecBlock {
    Param *ln1G, *ln1B, *Wq, *bq, *Wk, *bk, *Wv, *bv, *Wo, *bo;   // 稀疏因果自注意
    Param *ln2G, *ln2B, *Cq, *bcq, *Ck, *bck, *Cv, *bcv, *Co, *bco; // 交叉注意
    Param *ln3G, *ln3B, *W1, *b1, *W2, *b2;                       // FFN
  };

  std::vector<EncBlock> enc;
  std::vector<DecBlock> dec;

  explicit LiteLT(const Config& c);

  // 训练一步：前向 + loss + 手写反向（梯度累加进 reg）
  // tgt 已含 EOS、已 PAD；nar=true 走 Mask-Predict 训练
  float train_batch(const Ids& src, const Ids& tgt, bool nar, RNG& rng);

  // 推理用全并行解码（NAR 用）
  Tensor encode(const Ids& src);                       // (B,S,d)
  // srcValid：源端 PAD 掩码；训练与 AR 推理都掩，NAR 推理若漏传就会
  // 让交叉注意力去注意 PAD，分布与训练不一致
  Tensor decode_parallel(const Tensor& encOut, const Ids& decIn,
                         const std::vector<uint8_t>* srcValid = nullptr);  // (B,T,V)
  Tensor logits_of(const Tensor& h);                   // h·Eᵀ + b
  size_t params() const { return reg.numel(); }

 private:
  friend struct InferAccess;

  Tensor forward_enc(const Ids& ids, bool train, RNG* rng,
                     std::vector<EncCache>* cache, const std::vector<uint8_t>* valid);
  Tensor forward_dec(const Ids& decIn, const Tensor& encOut, bool train, RNG* rng,
                     std::vector<DecCache>* cache, const std::vector<uint8_t>* srcValid);
  void backward_enc(const Ids& srcIds, const Tensor& dEncOut,
                    std::vector<EncCache>& cache);
  void backward_dec(const Ids& decIn, const Tensor& dLogits,
                    std::vector<DecCache>& cache, Tensor& dEncOut);
};

}  // namespace litelt
