// litelt/layers/model.h
#pragma once
#include "attention.h"
#include "ffn.h"
#include "layernorm.h"
#include "embedding.h"
#include <memory>

namespace litelt {

// Pre-LN 残差：out = x + sub(ln(x))。backward 链序：内层先算、外层先回传
template <typename S>
class EncoderLayer : public Layer<S> {
public:
    using Mat = MatS<S>;
    LayerNorm<S> ln1, ln2;
    SparseAttention<S> attn;
    FFN<S> ffn;

    EncoderLayer(int d, int f, int hidden, int window, const std::vector<int>& globals)
        : ln1(d), ln2(d), attn(d, window, false, globals), ffn(d, hidden) {}

    Mat forward(const Mat& x) {
        x1_c = x + attn.forward(ln1.forward(x));
        return x1_c + ffn.forward(ln2.forward(x1_c));
    }

    Mat backward(const Mat& dy) {
        Mat d_x1 = dy + ln2.backward(ffn.backward(dy));
        return d_x1 + ln1.backward(attn.backward(d_x1));
    }

    void attach(ParamRegistry<S>& reg, const std::string& p) override {
        ln1.attach(reg, p + ".ln1"); ln2.attach(reg, p + ".ln2");
        attn.attach(reg, p + ".attn"); ffn.attach(reg, p + ".ffn");
    }

protected:
    using Layer<S>::training_;

    void on_mode_changed() override {
        if (training_) { ln1.train(); ln2.train(); attn.train(); ffn.train(); }
        else           { ln1.eval();  ln2.eval();  attn.eval();  ffn.eval();  }
    }

private:
    Mat x1_c;
};

// 解码器自注意力固定为 LinearAttention（causal）——这是 AR 增量
// forward_step 的前提；若换 Sparse 需回退全量重算路径
template <typename S>
class DecoderLayer : public Layer<S> {
public:
    using Mat = MatS<S>;
    LayerNorm<S> ln1, ln2, ln3;
    LinearAttention<S> self_attn;
    CrossAttention<S> cross_attn;
    FFN<S> ffn;

    DecoderLayer(int d, int f, int hidden)
        : ln1(d), ln2(d), ln3(d), self_attn(d, f, true), cross_attn(d, f), ffn(d, hidden) {}

    Mat forward(const Mat& x, const Mat& mem) {
        x1_c = x + self_attn.forward(ln1.forward(x));
        Mat c = cross_attn.forward(ln2.forward(x1_c), mem);
        x2_c = x1_c + c;
        return x2_c + ffn.forward(ln3.forward(x2_c));
    }

    // dmem 为出参累加
    Mat backward(const Mat& dy, Mat& dmem) {
        Mat d_x2 = dy + ln3.backward(ffn.backward(dy));
        auto [d_a2, dm] = cross_attn.backward(d_x2);
        dmem += dm;
        // cross_attn 的输入是 ln2(x1)：必须经 ln2.backward 才能回到 x1
        Mat d_x1 = d_x2 + ln2.backward(d_a2);
        return d_x1 + ln1.backward(self_attn.backward(d_x1));
    }

    // AR 增量单 token 前向：调用方保证先 reset_cache / set_mem
    Mat forward_row(const Mat& x_row) {           // 1×D
        Mat h = x_row + self_attn.forward_step(ln1.forward(x_row));
        Mat c = cross_attn.forward_step(ln2.forward(h));
        Mat x2 = h + c;
        return x2 + ffn.forward(ln3.forward(x2));
    }

    void reset_cache(const Mat& mem) {
        self_attn.reset_cache();
        cross_attn.set_mem(mem);
    }

    void attach(ParamRegistry<S>& reg, const std::string& p) override {
        ln1.attach(reg, p + ".ln1"); ln2.attach(reg, p + ".ln2"); ln3.attach(reg, p + ".ln3");
        self_attn.attach(reg, p + ".sa"); cross_attn.attach(reg, p + ".ca");
        ffn.attach(reg, p + ".ffn");
    }

protected:
    using Layer<S>::training_;

    void on_mode_changed() override {
        if (training_) { ln1.train(); ln2.train(); ln3.train(); self_attn.train(); cross_attn.train(); ffn.train(); }
        else           { ln1.eval();  ln2.eval();  ln3.eval();  self_attn.eval();  cross_attn.eval();  ffn.eval();  }
    }

private:
    Mat x1_c, x2_c;
};

// ---------- LiteLT 主模型 ----------
template <typename S>
class LiteLT : public Layer<S> {
public:
    using Mat = MatS<S>;
    // 依赖基类名字显式引入；eval 在基类是 public，这里必须仍放在 public 段
    using Layer<S>::eval;
    int vocab_, d_, max_len_, f_, hidden_, window_;
    Embedding<S> src_emb, tgt_emb;
    PositionalEncoding<S> src_pos, tgt_pos;
    std::vector<EncoderLayer<S>> encs;
    std::vector<DecoderLayer<S>> decs;
    LayerNorm<S> final_ln;
    Linear<S> head;
    Mat mem_cache_;

    LiteLT(int vocab, int d, int max_len, int f, int hidden, int window,
           int n_enc, int n_dec, const std::vector<int>& globals)
        : vocab_(vocab), d_(d), max_len_(max_len), f_(f), hidden_(hidden), window_(window),
          src_emb(vocab, d), tgt_emb(vocab, d),
          src_pos(max_len, d), tgt_pos(max_len, d),
          final_ln(d), head(d, vocab, false) {
        encs.reserve(n_enc); decs.reserve(n_dec);
        for (int i = 0; i < n_enc; ++i) encs.emplace_back(d, f, hidden, window, globals);
        for (int i = 0; i < n_dec; ++i) decs.emplace_back(d, f, hidden);
    }

    Mat encode(const IVec& src) {
        Mat x = src_emb.forward(src);
        x = src_pos.forward(x);
        for (auto& l : encs) x = l.forward(x);
        return x;
    }

    Mat decode_train(const IVec& tgt_in, const Mat& mem) {
        Mat x = tgt_emb.forward(tgt_in);
        x = tgt_pos.forward(x);
        for (auto& l : decs) x = l.forward(x, mem);
        x = final_ln.forward(x);
        return head.forward(x);
    }

    Mat forward_train(const IVec& src, const IVec& tgt_in) {
        mem_cache_ = encode(src);
        return decode_train(tgt_in, mem_cache_);
    }

    void backward_train(const Mat& dlogits) {
        Mat dh = head.backward(dlogits);
        dh = final_ln.backward(dh);
        Mat dmem = Mat::Zero(mem_cache_.rows(), mem_cache_.cols());
        for (int i = (int)decs.size() - 1; i >= 0; --i) dh = decs[i].backward(dh, dmem);
        tgt_pos.backward(dh);
        tgt_emb.backward(dh);
        Mat dm = dmem;
        for (int i = (int)encs.size() - 1; i >= 0; --i) dm = encs[i].backward(dm);
        src_pos.backward(dm);
        src_emb.backward(dm);
    }

    // ---------- 生成 ----------
    // AR 无 cache：每步全量重算（O(T^2)），作为正确性基线
    IVec generate_ar(const IVec& src, int bos, int eos, int max_new) {
        eval();
        Mat mem = encode(src);
        std::vector<int> toks{bos};
        for (int step = 0; step < max_new; ++step) {
            IVec in(toks.size());
            for (size_t i = 0; i < toks.size(); ++i) in(i) = toks[i];
            Mat logits = decode_train(in, mem);
            int next = argmax_row(logits.row(logits.rows() - 1));
            toks.push_back(next);
            if (next == eos) break;
        }
        IVec out((int)toks.size());
        for (size_t i = 0; i < toks.size(); ++i) out(i) = toks[i];
        return out;
    }

    // AR 有 cache：LinearAttention running state + Cross mem 缓存。
    // 每步 O(d^2)，与无 cache 对比可量化加速比
    IVec generate_ar_cached(const IVec& src, int bos, int eos, int max_new) {
        eval();
        Mat mem = encode(src);
        for (auto& l : decs) l.reset_cache(mem);
        // 位置必须逐 token 递增：tgt_pos.forward 只会取 P 的前 n 行，
        // 增量路径每次只喂 1 行，若复用它会把每个 token 都当成位置 0。
        Mat h = tgt_emb.forward(IVec::Constant(1, bos));
        h = h + tgt_pos.P.row(0);
        std::vector<int> toks{bos};
        for (int step = 0; step < max_new; ++step) {
            for (auto& l : decs) h = l.forward_row(h);
            Mat logits = head.forward(final_ln.forward(h));
            int next = argmax_row(logits.row(0));
            toks.push_back(next);
            if (next == eos) break;
            if (step + 2 > max_len_) break;          // 位置越界保护
            Mat nx = tgt_emb.forward(IVec::Constant(1, next));
            h = nx + tgt_pos.P.row(step + 1);
        }
        IVec out((int)toks.size());
        for (size_t i = 0; i < toks.size(); ++i) out(i) = toks[i];
        return out;
    }

    // 并行生成（Mask-Predict）：余弦调度逐轮解锁 Top-K
    IVec generate_parallel(const IVec& src, int bos, int eos, int mask_id,
                           int out_len, int rounds) {
        eval();
        Mat mem = encode(src);
        std::vector<int> toks(out_len, mask_id);
        toks[0] = bos;
        int remaining = out_len - 1;
        for (int r = 0; r < rounds; ++r) {
            IVec in(out_len);
            for (int i = 0; i < out_len; ++i) in(i) = toks[i];
            Mat logits = decode_train(in, mem);
            bool last = (r == rounds - 1);
            int k = last ? remaining
                         : std::max(1, (int)std::ceil(remaining * 0.5));
            // 每个未定位置取 argmax 及其置信度
            std::vector<std::pair<float, int>> cand;   // {conf, pos}
            std::vector<int> pred(out_len, 0);
            for (int i = 0; i < out_len; ++i) {
                if (toks[i] != mask_id) continue;
                pred[i] = argmax_row(logits.row(i));
                float p = softmax_max(logits.row(i));
                cand.push_back({p, i});
            }
            std::sort(cand.begin(), cand.end(),
                      [](auto& a, auto& b) { return a.first > b.first; });
            int fix = std::min(k, (int)cand.size());
            for (int i = 0; i < fix; ++i) toks[cand[i].second] = pred[cand[i].second];
            remaining -= fix;
            if (remaining <= 0) break;
        }
        IVec out(out_len);
        for (int i = 0; i < out_len; ++i) out(i) = toks[i];
        return out;
    }

    // ω 等非参数张量清单：WeightIO 序列化必须包含，否则加载后推理与训练不一致
    std::vector<std::pair<std::string, Tensor*>> extra_tensors() {
        std::vector<std::pair<std::string, Tensor*>> v;
        for (size_t i = 0; i < decs.size(); ++i) {
            v.push_back({"dec." + std::to_string(i) + ".sa.omega",
                         reinterpret_cast<Tensor*>(&decs[i].self_attn.omega)});
            v.push_back({"dec." + std::to_string(i) + ".ca.omega",
                         reinterpret_cast<Tensor*>(&decs[i].cross_attn.omega)});
        }
        return v;
    }

    void attach(ParamRegistry<S>& reg, const std::string& p) override {
        src_emb.attach(reg, p + ".src_emb"); tgt_emb.attach(reg, p + ".tgt_emb");
        src_pos.attach(reg, p + ".src_pos"); tgt_pos.attach(reg, p + ".tgt_pos");
        for (size_t i = 0; i < encs.size(); ++i)
            encs[i].attach(reg, p + ".enc." + std::to_string(i));
        for (size_t i = 0; i < decs.size(); ++i)
            decs[i].attach(reg, p + ".dec." + std::to_string(i));
        final_ln.attach(reg, p + ".final_ln");
        head.attach(reg, p + ".head");
    }

protected:
    using Layer<S>::training_;

    void on_mode_changed() override {
        if (training_) { src_emb.train(); tgt_emb.train(); src_pos.train(); tgt_pos.train();
                         final_ln.train(); head.train();
                         for (auto& l : encs) l.train(); for (auto& l : decs) l.train(); }
        else           { src_emb.eval();  tgt_emb.eval();  src_pos.eval();  tgt_pos.eval();
                         final_ln.eval();  head.eval();
                         for (auto& l : encs) l.eval();  for (auto& l : decs) l.eval(); }
    }

private:
    static int argmax_row(const Eigen::Matrix<S, 1, -1>& r) {
        int idx = 0; r.maxCoeff(&idx); return idx;
    }

    static float softmax_max(const Eigen::Matrix<S, 1, -1>& r) {
        S mx = r.maxCoeff();
        S sum = S(0);
        for (int i = 0; i < r.size(); ++i) sum += std::exp(r(i) - mx);
        return float(std::exp(r.maxCoeff() - mx) / sum);
    }
};

}
