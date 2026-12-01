#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "litelt/model.h"
#include "litelt/trainer.h"
using namespace litelt;
int main(int argc, char** argv) {
  Config c;
  const char* data = "data/copy.bin";
  bool nar = false;
  int epochs = 5, batch = 16, total = 400, warmup = 40, logEvery = 20;
  float lr = 3e-3f;
  const char* out = "data/model.litelt";
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--data")) data = argv[++i];
    else if (!strcmp(argv[i], "--nar")) nar = true;
    else if (!strcmp(argv[i], "--epochs")) epochs = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--batch")) batch = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--steps")) total = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--warmup")) warmup = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--lr")) lr = atof(argv[++i]);
    else if (!strcmp(argv[i], "--d")) c.d_model = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--ff")) c.d_ff = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--heads")) c.n_heads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--enc")) c.n_enc = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--dec")) c.n_dec = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--maxlen")) c.max_len = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--window")) c.window = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--feat")) c.feat = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--out")) out = argv[++i];
    else if (!strcmp(argv[i], "--mask-ratio")) c.mask_ratio = atof(argv[++i]);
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
  LiteLT m(c);
  printf("params: %zu\n", m.params());
  Trainer tr(&m, std::move(samples), nar);
  tr.run(epochs, batch, lr, warmup, total, logEvery, out);
  return 0;
}
