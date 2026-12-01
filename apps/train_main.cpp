#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "litelt/model.h"
#include "litelt/trainer.h"
#include "litelt/weight_io.h"

using namespace litelt;

int main(int argc, char** argv) {
  // 重定向到文件时 stdout 是全缓冲的，训练曲线会成块出现；训练日志必须实时
  setvbuf(stdout, nullptr, _IONBF, 0);
  Config c;
  const char* data = "data/copy.bin";
  bool nar = false;
  int epochs = 5, batch = 16, total = 400, warmup = 40, logEvery = 20;
  float lr = 3e-3f, clip = 1.0f;
  int evalN = 200;
  bool evalOnly = false;
  const char* out = "data/model.litelt";
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--data")) data = argv[++i];
    else if (!strcmp(argv[i], "--nar")) nar = true;
    else if (!strcmp(argv[i], "--epochs")) epochs = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--batch")) batch = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--steps")) total = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--warmup")) warmup = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--lr")) lr = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--d")) c.d_model = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--ff")) c.d_ff = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--heads")) c.n_heads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--enc")) c.n_enc = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--dec")) c.n_dec = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--maxlen")) c.max_len = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--window")) c.window = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--feat")) c.feat = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--out")) out = argv[++i];
    else if (!strcmp(argv[i], "--mask-ratio")) c.mask_ratio = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--dropout")) c.dropout = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--clip")) clip = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--eval-n")) evalN = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--eval-only")) evalOnly = true;
    else if (!strcmp(argv[i], "--model")) out = argv[++i];
  }

  // 读数据
  FILE* f = fopen(data, "rb");
  if (!f) { fprintf(stderr, "no data: %s\n", data); return 1; }
  int n; fread(&n, 4, 1, f);
  std::vector<std::vector<int>> samples(n);
  for (int i = 0; i < n; ++i) {
    int len; fread(&len, 4, 1, f);
    samples[i].resize(len);
    fread(samples[i].data(), 4, len, f);
  }
  fclose(f);

  int vocab = 0;
  for (auto& s : samples) for (int id : s) vocab = std::max(vocab, id + 1);
  c.vocab = std::max(vocab, 16);
  printf("data: %d samples, vocab=%d, mode=%s\n", n, c.vocab, nar ? "NAR" : "AR");
  printf("cfg: d=%d ff=%d heads=%d enc=%d dec=%d feat=%d dropout=%.2f "
         "lr=%.2e warmup=%d steps=%d clip=%.2f\n",
         c.d_model, c.d_ff, c.n_heads, c.n_enc, c.n_dec, c.feat, c.dropout,
         lr, warmup, total, clip);

  // 只评测：加载已保存的权重，用同一套留出集划分算指标，不重新训练
  if (evalOnly) {
    Config mc;
    if (!WeightIO::read_cfg(mc, out)) { fprintf(stderr, "bad model: %s\n", out); return 1; }
    printf("eval cfg: d=%d feat=%d dropout=%.2f mode=%s\n",
           mc.d_model, mc.feat, mc.dropout, nar ? "NAR" : "AR");
    LiteLT m2(mc);
    if (!WeightIO::load(m2, out)) { fprintf(stderr, "load fail: %s\n", out); return 1; }
    Trainer tr2(&m2, std::move(samples), nar);
    float em2 = 0.f, ta2 = 0.f;
    tr2.evaluate(evalN, &em2, &ta2);
    printf("EVAL held-out(%d): exact_match=%.3f  token_acc=%.3f\n", evalN, em2, ta2);
    return 0;
  }

  LiteLT m(c);
  printf("params: %zu\n", m.params());
  Trainer tr(&m, std::move(samples), nar);
  tr.clip_norm = clip;
  tr.run(epochs, batch, lr, warmup, total, logEvery, out);

  // 判定标准：留出集贪心解码，而不是逐样本 loss
  float em = 0.f, ta = 0.f;
  tr.evaluate(evalN, &em, &ta);
  printf("EVAL held-out(%d): exact_match=%.3f  token_acc=%.3f\n", evalN, em, ta);
  return 0;
}
