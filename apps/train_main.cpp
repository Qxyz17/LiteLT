#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "litelm/dialog.h"
#include "litelm/trainer.h"
#include "litelm/weight_io.h"
using namespace litelm;
int main(int argc, char** argv) {
  // 默认值 = 接手文档 §4.7 冻结配置（8M token / batch 8 / lr 1e-3 / warmup 500）
  std::string data = "data/train.bin", out = "data/model.litelt";
  std::string ckptPrefix = "data/ckpt";
  long long tokens = 8000000, ckptEvery = 250000;
  int batch = 8, layers = 5, heads = 8, ctx = 256, logEvery = 100;
  int window = 96, nglobal = 4, feat = 32, vocab = 260;
  float lr = 1e-3f;
  int warmup = 500;
  bool nar = false;
  bool constLr = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(argv[++i]); };
    if (a == "--data") data = nx();
    else if (a == "--out") out = nx();
    else if (a == "--tokens") tokens = std::atoll(nx().c_str());
    else if (a == "--batch") batch = std::atoi(nx().c_str());
    else if (a == "--lr") lr = (float)std::atof(nx().c_str());
    else if (a == "--warmup") warmup = std::atoi(nx().c_str());
    else if (a == "--log") logEvery = std::atoi(nx().c_str());
    else if (a == "--ckpt-every") ckptEvery = std::atoll(nx().c_str());
    else if (a == "--ckpt-prefix") ckptPrefix = nx();
    else if (a == "--layers") layers = std::atoi(nx().c_str());
    else if (a == "--heads") heads = std::atoi(nx().c_str());
    else if (a == "--ctx") ctx = std::atoi(nx().c_str());
    else if (a == "--window") window = std::atoi(nx().c_str());
    else if (a == "--global") nglobal = std::atoi(nx().c_str());
    else if (a == "--feat") feat = std::atoi(nx().c_str());
    else if (a == "--vocab") vocab = std::atoi(nx().c_str());
    else if (a == "--nar") nar = true;
    else if (a == "--const-lr") constLr = true;   // 短程试跑：warmup 后恒定 lr
    else { std::printf("unknown arg: %s\n", a.c_str()); return 2; }
  }
  std::vector<DlgSample> corpus;
  if (!load_corpus(data, corpus)) { std::printf("load failed: %s\n", data.c_str()); return 1; }
  if (nar && vocab < 261) {
    // NAR 用 260=<mask>，vocab 必须 261，否则 <mask> 被钳成 <eos>(259)（README 已知限制）
    std::printf("FATAL: --nar needs --vocab 261 (mask id 260)\n");
    return 2;
  }
  std::printf("corpus %zu samples\n", corpus.size());
  Config c;
  c.vocab = vocab; c.d_model = 384; c.max_len = ctx; c.n_heads = heads;
  c.d_ff = 1536; c.n_enc = layers; c.n_dec = layers;
  c.window = window; c.n_global = nglobal; c.feat = feat;
  if (nar) c.mask_ratio = 0.15f;
  LiteLM m(c);
  std::printf("params: %zu  d=%d layers=%d heads=%d ctx=%d\n", m.params(),
              c.d_model, layers, heads, ctx);
  Trainer tr(&m, corpus, nar);
  std::printf("val loss @init: %.4f\n", tr.eval_loss(batch));
  tr.run(batch, lr, warmup, tokens, logEvery, out, ckptEvery, ckptPrefix, constLr);
  std::printf("val loss @end: %.4f  tokens %.2fM\n", tr.eval_loss(batch),
              tr.tokens() / 1e6);
  return 0;
}
