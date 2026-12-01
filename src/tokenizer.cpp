#include "litelt/tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>

namespace litelt {

static const char* SPECIALS[5] = {"<pad>", "<unk>", "<bos>", "<eos>", "<mask>"};

void BPETokenizer::train(const std::string& corpusPath, int vocabSize) {
  id2tok_.clear(); tok2id_.clear(); mergeTo_.clear();
  for (int i = 0; i < 5; ++i) { id2tok_.push_back(SPECIALS[i]); }
  // 基础字符表：可见 ASCII
  for (int c = 32; c < 127; ++c) id2tok_.push_back(std::string(1, (char)c));
  for (auto& t : id2tok_) tok2id_[t] = (int)tok2id_.size(), tok2id_[t] = tok2id_.size();
  // 重建索引
  tok2id_.clear();
  for (int i = 0; i < (int)id2tok_.size(); ++i) tok2id_[id2tok_[i]] = i;

  FILE* f = fopen(corpusPath.c_str(), "rb");
  if (!f) return;

  std::vector<std::vector<int>> seqs;
  std::string line;
  int ch;
  while ((ch = fgetc(f)) != EOF) {
    if (ch == '\n') {
      if (!line.empty()) {
        std::vector<int> s;
        for (char c : line) {
          auto it = tok2id_.find(std::string(1, c));
          s.push_back(it != tok2id_.end() ? it->second : 1);
        }
        seqs.push_back(std::move(s));
        line.clear();
      }
    } else line.push_back((char)ch);
  }
  if (!line.empty()) {
    std::vector<int> s;
    for (char c : line) {
      auto it = tok2id_.find(std::string(1, c));
      s.push_back(it != tok2id_.end() ? it->second : 1);
    }
    seqs.push_back(std::move(s));
  }
  fclose(f);

  // 迭代合并最高频相邻对
  while ((int)id2tok_.size() < vocabSize) {
    std::map<std::pair<int, int>, int> freq;
    for (auto& s : seqs)
      for (size_t i = 0; i + 1 < s.size(); ++i) freq[{s[i], s[i + 1]}]++;
    if (freq.empty()) break;
    auto best = std::max_element(freq.begin(), freq.end(),
        [](auto& a, auto& b) { return a.second < b.second; });
    if (best->second < 2) break;
    int newId = (int)id2tok_.size();
    id2tok_.push_back(id2tok_[best->first.first] + id2tok_[best->first.second]);
    tok2id_[id2tok_.back()] = newId;
    mergeTo_[(long long)best->first.first << 32 | (unsigned)best->first.second] = newId;
    for (auto& s : seqs)
      for (size_t i = 0; i + 1 < s.size();)
        if (s[i] == best->first.first && s[i + 1] == best->first.second) {
          s[i] = newId; s.erase(s.begin() + i + 1);
        } else ++i;
  }
}

std::vector<int> BPETokenizer::encode(const std::string& text) const {
  std::vector<int> s;
  for (char c : text) {
    auto it = tok2id_.find(std::string(1, c));
    s.push_back(it != tok2id_.end() ? it->second : 1);
  }
  bool changed = true;
  while (changed) {
    changed = false;
    int bestRank = 1 << 30, bestPos = -1, bestId = -1;
    for (size_t i = 0; i + 1 < s.size(); ++i) {
      auto it = mergeTo_.find((long long)s[i] << 32 | (unsigned)s[i + 1]);
      if (it != mergeTo_.end() && it->second < bestRank) {
        bestRank = it->second; bestPos = (int)i; bestId = it->second;
      }
    }
    if (bestPos >= 0) {
      s[bestPos] = bestId; s.erase(s.begin() + bestPos + 1);
      changed = true;
    }
  }
  return s;
}

std::string BPETokenizer::decode(const std::vector<int>& ids) const {
  std::string out;
  for (int id : ids) {
    if (id <= 4) continue;  // 特殊 token 不输出
    if (id < (int)id2tok_.size()) out += id2tok_[id];
  }
  return out;
}

bool BPETokenizer::save(const std::string& path) const {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) return false;
  int32_t n = (int32_t)id2tok_.size();
  fwrite(&n, 4, 1, f);
  for (auto& t : id2tok_) {
    int32_t len = (int32_t)t.size();
    fwrite(&len, 4, 1, f); fwrite(t.data(), 1, len, f);
  }
  int32_t mn = (int32_t)mergeTo_.size();
  fwrite(&mn, 4, 1, f);
  for (auto& kv : mergeTo_) {
    int32_t a = (int32_t)(kv.first >> 32), b = (int32_t)(kv.first & 0xffffffff);
    fwrite(&a, 4, 1, f); fwrite(&b, 4, 1, f); fwrite(&kv.second, 4, 1, f);
  }
  fclose(f);
  return true;
}

bool BPETokenizer::load(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return false;
  id2tok_.clear(); tok2id_.clear(); mergeTo_.clear();
  int32_t n; fread(&n, 4, 1, f);
  for (int i = 0; i < n; ++i) {
    int32_t len; fread(&len, 4, 1, f);
    std::string t(len, 0);
    fread(t.data(), 1, len, f);
    tok2id_[t] = (int)id2tok_.size();
    id2tok_.push_back(t);
  }
  int32_t mn; fread(&mn, 4, 1, f);
  for (int i = 0; i < mn; ++i) {
    int32_t a, b, id;
    fread(&a, 4, 1, f); fread(&b, 4, 1, f); fread(&id, 4, 1, f);
    mergeTo_[(long long)a << 32 | (unsigned)b] = id;
  }
  fclose(f);
  return true;
}

}  // namespace litelt
