// 验证集 loss（与 Trainer::eval_loss 完全同口径：同一 shuffle 种子 7 的 val 切分、
// batch 8、dropout 关闭）。训练日志里的 loss 是「单 batch 训练 loss」，会随 batch 组成
// 在 1.1~2.6 间波动；本工具在固定 val 子集上给出可比的学习曲线，用来判断第 6 节 D 项
// 「loss 平滑下降无发散」。
// 用法： valloss <model.litelt> [data/train.bin]
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "litelm/trainer.h"
#include "litelm/weight_io.h"
using namespace litelm;
int main(int argc, char** argv) {
  std::string model = argc > 1 ? argv[1] : "data/model.litelt";
  std::string data = argc > 2 ? argv[2] : "data/train.bin";
  Config c;
  if (!WeightIO::read_cfg(c, model)) { std::printf("cfg read failed: %s\n", model.c_str()); return 1; }
  LiteLM m(c);
  if (!WeightIO::load(m, model)) { std::printf("load failed: %s\n", model.c_str()); return 1; }
  std::vector<DlgSample> corpus;
  if (!load_corpus(data, corpus)) { std::printf("data load failed\n"); return 1; }
  Trainer tr(&m, corpus, false);
  float vl = tr.eval_loss(8);
  std::printf("%s  val_loss=%.4f  (val=%zu samples)\n", model.c_str(), vl, tr.val().size());
  return 0;
}
