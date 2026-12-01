#include <cstdio>
#include <cstdlib>

#include "litelt/tokenizer.h"

using namespace litelt;

int main(int argc, char** argv) {
  const char* corpus = argc > 1 ? argv[1] : "data/corpus.txt";
  int vs = argc > 2 ? atoi(argv[2]) : 256;
  const char* out = argc > 3 ? argv[3] : "data/model.bpe";
  BPETokenizer tok;
  tok.train(corpus, vs);
  tok.save(out);
  printf("BPE trained: vocab=%d -> %s\n", tok.vocabSize(), out);
  return 0;
}
