#pragma once
#include <string>
#include <unordered_map>
#include <vector>

namespace litelt {

class BPETokenizer {
 public:
  void train(const std::string& corpusPath, int vocabSize);
  bool save(const std::string& path) const;
  bool load(const std::string& path);
  std::vector<int> encode(const std::string& text) const;
  std::string decode(const std::vector<int>& ids) const;
  int vocabSize() const { return (int)id2tok_.size(); }
  const std::vector<std::string>& vocab() const { return id2tok_; }

 private:
  std::vector<std::string> id2tok_;
  std::unordered_map<std::string, int> tok2id_;
  std::unordered_map<long long, int> mergeTo_;  // (a<<32|b) -> merged id
};

}  // namespace litelt
