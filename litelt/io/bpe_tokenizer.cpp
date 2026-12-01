// litelt/io/bpe_tokenizer.cpp
#include "bpe_tokenizer.h"
#include <cctype>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace litelt {

// 极简 JSON 扁平对象解析，仅支持 {"key": int, ...}
static std::string unescape(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            char c = s[++i];
            switch (c) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case '"': out += '"';  break;
                case '\\': out += '\\'; break;
                case '/': out += '/';  break;
                default: out += c; break;   // \uXXXX 未处理（已知缺口）
            }
        } else out += s[i];
    }
    return out;
}

bool BPETokenizer::load(const std::string& vocab_json, const std::string& merges_txt) {
    std::ifstream vf(vocab_json);
    if (!vf) return false;
    std::string buf((std::istreambuf_iterator<char>(vf)), std::istreambuf_iterator<char>());

    size_t pos = buf.find('{');
    while (pos != std::string::npos) {
        size_t ks = buf.find('"', pos);
        if (ks == std::string::npos) break;
        size_t ke = buf.find('"', ks + 1);
        if (ke == std::string::npos) break;
        std::string key = unescape(buf.substr(ks + 1, ke - ks - 1));
        size_t colon = buf.find(':', ke);
        if (colon == std::string::npos) break;
        int id = std::atoi(buf.c_str() + colon + 1);
        vocab_[key] = id;
        pos = buf.find('"', buf.find(',', colon) == std::string::npos
                        ? buf.size() : buf.find(',', colon));
        if (pos == std::string::npos) break;
    }

    if (vocab_.count("<pad>"))  pad_id_  = vocab_.at("<pad>");
    if (vocab_.count("<bos>"))  bos_id_  = vocab_.at("<bos>");
    if (vocab_.count("<eos>"))  eos_id_ = vocab_.at("<eos>");
    if (vocab_.count("<mask>")) mask_id_ = vocab_.at("<mask>");

    std::ifstream mf(merges_txt);
    if (!mf) return vocab_.size() > 4;
    std::string line; int rank = 0;
    while (std::getline(mf, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string a, b;
        if (ss >> a >> b) ranks_[{a, b}] = rank++;
    }
    return vocab_.size() > 4;
}

std::vector<int> BPETokenizer::merge_word_(const std::string& w) const {
    std::vector<std::string> syms;
    for (char c : w) syms.push_back(std::string(1, c));

    for (;;) {
        int best = -1; size_t bi = 0;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            auto it = ranks_.find({syms[i], syms[i + 1]});
            if (it != ranks_.end() && (best < 0 || it->second < best)) {
                best = it->second; bi = i;
            }
        }
        if (best < 0) break;
        syms[bi] = syms[bi] + syms[bi + 1];
        syms.erase(syms.begin() + bi + 1);
    }

    std::vector<int> ids;
    for (auto& s : syms) {
        auto it = vocab_.find(s);
        if (it != vocab_.end()) ids.push_back(it->second);
    }
    return ids;
}

std::vector<int> BPETokenizer::encode(const std::string& text) const {
    std::vector<int> out;
    std::string word;
    auto flush = [&]() {
        if (!word.empty()) {
            auto ids = merge_word_(word);
            out.insert(out.end(), ids.begin(), ids.end());
            word.clear();
        }
    };
    for (char c : text) {
        if (std::isalnum((unsigned char)c)) word += c;
        else {
            flush();
            if (!std::isspace((unsigned char)c)) {
                auto it = vocab_.find(std::string(1, c));
                if (it != vocab_.end()) out.push_back(it->second);
            }
        }
    }
    flush();
    return out;
}

std::string BPETokenizer::decode(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids) {
        for (auto& kv : vocab_)     // O(V) 反查——仅用于调试输出，性能不敏感
            if (kv.second == id) { out += kv.first; out += ' '; break; }
    }
    return out;
}

}
