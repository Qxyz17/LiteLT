#pragma once
#include "param.h"
namespace litelm {
// LiteLT v1：byte 级 seq2seq 对话模型
// 词表 260 = 256 个字节 + <pad>/<user>/<assistant>/<eos>
// encoder 只吃 <user>+U；decoder 只吃 <assistant>+R，永不接触用户话。
struct Config {
  int vocab = 260, d_model = 384, max_len = 256, n_heads = 8, d_ff = 1536;
  int n_enc = 5, n_dec = 5;
  int window = 96, n_global = 4, feat = 32;   // 稀疏窗口 / 全局token / FAVOR+ 特征数
  float dropout = 0.1f, mask_ratio = 0.15f;   // mask_ratio 仅掩蔽消融使用
  int nar_rounds = 2;
  uint64_t seed = 42;
};
enum : int {
  TOK_PAD = 256,     // 编码器右填充 + batch 定长
  TOK_USER = 257,    // 编码器首 token
  TOK_ASST = 258,    // 解码器首 token（起始符号）
  TOK_EOS = 259,     // 回复终止
  TOK_MASK = 260     // 仅掩蔽消融启用（vocab 261），主训练不用
};
inline constexpr int kVBaseVocab = 260;
// 解码器输入拼装（训练侧唯一入口，layout_check 直接断言）：
//   D_in[0] = <assistant>(258)；D_in[t] = tgt[t-1]，tgt[t-1] 为 PAD 时填 PAD。
// 配 tgt = R + [<eos>] 即得 D_in = <assistant> + R（右侧填充区为 PAD，不掺 EOS）。
void build_dec_in(const Ids& tgt, Ids& decIn);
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
class LiteLM {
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
  explicit LiteLM(const Config& c);
  // 训练一步：前向 + loss + 手写反向（梯度累加进 reg）
  // src = [<user>]+U（PAD 右填充）；tgt = R+[<eos>]（PAD 右填充）
  // 反向只对 tgt != PAD 的位置计损（PAD loss mask，常开）
  float train_batch(const Ids& src, const Ids& tgt, bool nar, RNG& rng);
  Tensor encode(const Ids& src);                       // (B,S,d)
  // srcValid 为空时不屏蔽 PAD；带 PAD 的输入必须传，否则交叉注意力会掺入 padding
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
}  // namespace litelm
