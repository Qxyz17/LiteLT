// litelt/rng.h
#pragma once
#include <random>
#include <string>
#include <unordered_map>

namespace litelt {

// 种子 = base ^ hash(name)。std::hash 跨编译器不可复现，同工具链内确定。
// 流名必须全局唯一；"init" 流被所有层共享，可复现性依赖固定构造顺序。
class Rng {
    uint32_t base_seed_;
    std::unordered_map<std::string, std::mt19937> streams_;
public:
    explicit Rng(uint32_t seed) : base_seed_(seed) {}

    std::mt19937& get(const std::string& name) {
        auto it = streams_.find(name);
        if (it == streams_.end()) {
            uint32_t s = base_seed_ ^ static_cast<uint32_t>(std::hash<std::string>{}(name));
            it = streams_.emplace(name, std::mt19937(s)).first;
        }
        return it->second;
    }
};

Rng& global_rng();
void set_global_seed(uint32_t seed);

}
