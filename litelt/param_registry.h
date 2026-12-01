// litelt/param_registry.h
#pragma once
#include "config.h"
#include <cassert>
#include <deque>
#include <string>
#include <unordered_map>

namespace litelt {

template <typename S>
struct ParamRef {
    MatS<S>* value; MatS<S>* grad; MatS<S>* m; MatS<S>* v;
    bool exclude_wd;
};

template <typename S>
class ParamRegistry {
    // deque：节点地址稳定，扩容后 map 内指针不悬垂
    std::deque<std::pair<std::string, ParamRef<S>>> refs_;
    std::unordered_map<std::string, ParamRef<S>*> map_;
public:
    void register_param(const std::string& name, MatS<S>& value, MatS<S>& grad,
                        MatS<S>& m, MatS<S>& v, bool exclude_wd = false) {
        assert(map_.find(name) == map_.end() && "duplicate param name");
        refs_.emplace_back(name, ParamRef<S>{&value, &grad, &m, &v, exclude_wd});
        map_[name] = &refs_.back().second;
    }

    ParamRef<S>* find(const std::string& name) {
        auto it = map_.find(name);
        return it != map_.end() ? it->second : nullptr;
    }

    const std::deque<std::pair<std::string, ParamRef<S>>>& all() const { return refs_; }

    void zero_grad() { for (auto& kv : refs_) kv.second.grad->setZero(); }

    long long numel() const {
        long long n = 0;
        for (auto& kv : refs_) n += kv.second.value->size();
        return n;
    }
};

template <typename S>
class Layer {
public:
    virtual ~Layer() = default;
    void train() { training_ = true;  on_mode_changed(); }
    void eval()  { training_ = false; on_mode_changed(); }
    virtual void attach(ParamRegistry<S>&, const std::string& prefix) = 0;
protected:
    bool training_ = true;
    virtual void on_mode_changed() {}   // 组合层必须覆写并下推子层
};

}
