// litelt/io/bpe_tokenizer.h
#pragma once
#include <string>
#include <vector>
#include <map>
#include <unordered_map>

namespace litelt {

// 简化 BPE：无 byte-level Unicode 映射、无 GPT-2 正则（按字母数字连续段
// + 单字符标点切词）。词内合并为朴素最优对循环（词长通常 <20，代价可忽略；
// 若用于超长 token 再换优先队列+链表版）。vocab.json 只支持扁平对象。
class BPETokenizer {
public:
    bool load(const std::string& vocab_json, const std::string& merges_txt);
    std::vector<int> encode(const std::string& text) const;   // 不含特殊 token
    std::string decode(const std::vector<int>& ids) const;
    int size() const { return (int)vocab_.size(); }
    int pad()  const { return pad_id_; }
    int bos()  const { return bos_id_; }
    int eos()  const { return eos_id_; }
    int mask() const { return mask_id_; }

private:
    std::unordered_map<std::string, int> vocab_;
    std::map<std::pair<std::string, std::string>, int> ranks_;
    int pad_id_ = 0, bos_id_ = 1, eos_id_ = 2, mask_id_ = 3;
    std::vector<int> merge_word_(const std::string& w) const;
};

}
