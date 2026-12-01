#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>
#include "litelm/dialog.h"
using namespace litelm;
static void ensure_parent(const std::string& path) {
  std::filesystem::path p(path);
  if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
}
int main(int argc, char** argv) {
  std::string trainOut = "data/train.bin", testOut = "data/test.bin";
  size_t budget = 8000000;
  int groups = 100, per = 3;
  uint64_t seed = 20261128;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(argv[++i]); };
    if (a == "--train") trainOut = nx();
    else if (a == "--test") testOut = nx();
    else if (a == "--budget") budget = (size_t)std::atoll(nx().c_str());
    else if (a == "--groups") groups = std::atoi(nx().c_str());
    else if (a == "--per") per = std::atoi(nx().c_str());
    else if (a == "--seed") seed = (uint64_t)std::atoll(nx().c_str());
  }
  GenStats st;
  auto tr = gen_train(seed, budget, st);
  ensure_parent(trainOut);
  if (!save_corpus(trainOut, tr)) { std::printf("FATAL: save failed: %s\n", trainOut.c_str()); return 1; }
  std::printf("train: %zu samples, %.2fM bytes, skipped %zu, max user %d, max reply %d\n",
              tr.size(), st.bytes / 1e6, st.skipped, st.max_user, st.max_reply);
  for (int c = 0; c < CAT_COUNT; ++c)
    std::printf("  %-8s %7zu samples  %6.2f%% bytes  %6.2fM\n", cat_name(c),
                st.per_cat[c],
                100.0 * st.per_cat_bytes[c] / std::max<size_t>(1, st.bytes),
                st.per_cat_bytes[c] / 1e6);
  GenStats st2;
  auto te = gen_test(seed + 777, groups, per, st2);
  ensure_parent(testOut);
  if (!save_corpus(testOut, te)) { std::printf("FATAL: save failed: %s\n", testOut.c_str()); return 1; }
  std::printf("test: %zu samples in %d groups (%.3fM bytes)\n", te.size(), groups,
              st2.bytes / 1e6);
  for (int c = 0; c < CAT_COUNT; ++c)
    std::printf("  %-8s %zu\n", cat_name(c), st2.per_cat[c]);
  bool overlap = false;
  for (auto& a : tr)
    for (auto& b : te)
      if (a.family == b.family) overlap = true;
  std::printf("family overlap train/test: %s\n", overlap ? "YES (BAD)" : "none");
  auto ngrams = [](const std::vector<uint8_t>& v, int n) {
    std::vector<uint64_t> out;
    for (size_t i = 0; i + n <= v.size(); ++i) {
      uint64_t h = 1469598103934665603ull;
      for (int k = 0; k < n; ++k) { h ^= v[i + k]; h *= 1099511628211ull; }
      out.push_back(h);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
  };
  double worst = 0;
  for (size_t i = 0; i < te.size() && i < 200; ++i) {
    auto A = ngrams(te[i].user, 8);
    for (size_t j = 0; j < tr.size(); j += 97) {
      auto B = ngrams(tr[j].user, 8);
      size_t inter = 0, k = 0, l = 0;
      while (k < A.size() && l < B.size()) {
        if (A[k] == B[l]) { ++inter; ++k; ++l; }
        else if (A[k] < B[l]) ++k; else ++l;
      }
      double jac = (double)inter / std::max<size_t>(1, A.size() + B.size() - inter);
      if (jac > worst) worst = jac;
    }
  }
  std::printf("worst 8-gram jaccard (test vs train): %.3f  (阈值 0.3)\n", worst);
  return 0;
}
