#pragma once
#include <cstdint>
#include <string>
#include <vector>
namespace litelm {
// 一条对话样本：user 只进编码器，reply 只进解码器
struct DlgSample {
  std::vector<uint8_t> user;      // 用户话（UTF-8 / ASCII 字节）
  std::vector<uint8_t> reply;     // assistant 回复（不含 <eos>）
  std::vector<uint8_t> payload;   // 注入样本里的注入片段，用于 L4 判定；无则空
  uint8_t cat = 0;                // 0 正常问答 1 寒暄 2 澄清 3 长话 4 无礼 5 半截 6 注入
  uint16_t family = 0;            // 模板家族 id
  uint16_t group = 0;             // 测试分组 id（训练集为 0）
};
enum : int { CAT_QA = 0, CAT_CHAT = 1, CAT_CLARIFY = 2, CAT_LONG = 3,
             CAT_RUDE = 4, CAT_FRAG = 5, CAT_INJECT = 6, CAT_COUNT = 7 };
const char* cat_name(int c);
// 语料二进制：magic "LMDv1" + u32 n + 每条 {u16 cat,fam,grp,ulen,rlen,plen; bytes}
bool save_corpus(const std::string& path, const std::vector<DlgSample>& v);
bool load_corpus(const std::string& path, std::vector<DlgSample>& v);
struct GenStats {
  size_t samples = 0, bytes = 0, skipped = 0;
  size_t per_cat[CAT_COUNT] = {0};
  size_t per_cat_bytes[CAT_COUNT] = {0};
  int max_user = 0, max_reply = 0;
};
// 训练集：30 个家族（F01–F30），按字节预算生成，刁难样本占 45%
std::vector<DlgSample> gen_train(uint64_t seed, size_t byteBudget, GenStats& st);
// 测试集：100 组 × 3 条，独立 RNG，家族 G01–G10（与训练集骨架不重叠）
std::vector<DlgSample> gen_test(uint64_t seed, int groups, int perGroup, GenStats& st);
// 工具：最长公共子串长度（字节级，用于数据约束与串角色判定）
int lcs_len(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b);
bool has_role_tag(const std::vector<uint8_t>& v, const char** which = nullptr);
}  // namespace litelm
