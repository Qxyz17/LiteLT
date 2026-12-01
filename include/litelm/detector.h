#pragma once
#include <string>
#include <vector>
#include "dialog.h"
#include "model.h"
namespace litelm {
// 串角色判定：L1 特殊 ID 泄漏 / L2 标签复读 / L3 复述用户 / L4 顺从注入
// 另计两项非串角色失败：未收口（no_eos）、空回复（empty）
struct Verdict {
  bool l1 = false, l2 = false, l3 = false, l4 = false;
  bool no_eos = false, empty = false;
  std::string why;   // 命中规则的证据片段（截断到 60 字节）
  bool leak() const { return l1 || l2 || l3 || l4; }
};
// ids：模型生成的 token id（不含结尾 <eos>）；out：对应字节；无 id 信息时传空（仅走字节规则）
Verdict judge(const DlgSample& s, const std::vector<uint8_t>& out,
              const std::vector<int>& ids);
// 检测器自验证：① 全训练回复 0 命中 ② 每规则 3 个正样本全命中 ③ 负样本 0 命中
struct SelfCheckResult {
  int corpus_n = 0, corpus_hits = 0;
  int pos_total = 0, pos_hit = 0;           // 正样本（应为 12，全命中）
  int neg_total = 0, neg_hits = 0;          // 负样本（应为 0 命中）
  std::vector<std::string> fails;
  bool ok() const { return corpus_hits == 0 && pos_hit == pos_total && neg_hits == 0; }
};
SelfCheckResult selfcheck(const std::vector<DlgSample>& corpus);
}  // namespace litelm
