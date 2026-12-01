// 生成 copy 任务数据：n 条随机 id 序列（5..vocab_hi），目标 = 源序列本身
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "litelt/tensor.h"

using namespace litelt;

int main(int argc, char** argv) {
  int n = argc > 1 ? atoi(argv[1]) : 2000;
  int vocabHi = argc > 2 ? atoi(argv[2]) : 60;
  int minL = argc > 3 ? atoi(argv[3]) : 4;
  int maxL = argc > 4 ? atoi(argv[4]) : 16;
  const char* out = argc > 5 ? argv[5] : "data/copy.bin";
  RNG rng(2026);
  FILE* f = fopen(out, "wb");
  if (!f) { fprintf(stderr, "cannot open %s\n", out); return 1; }
  fwrite(&n, 4, 1, f);
  for (int i = 0; i < n; ++i) {
    int len = rng.randint(minL, maxL);
    fwrite(&len, 4, 1, f);
    for (int j = 0; j < len; ++j) {
      int id = rng.randint(5, vocabHi - 1);
      fwrite(&id, 4, 1, f);
    }
  }
  fclose(f);
  printf("wrote %s: %d samples\n", out, n);
  return 0;
}
