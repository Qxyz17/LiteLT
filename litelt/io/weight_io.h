// litelt/io/weight_io.h
#pragma once
#include "../param_registry.h"
#include <string>
#include <utility>
#include <vector>

namespace litelt {

using ExtraTensor = std::pair<std::string, Tensor*>;   // ω 等非参数张量

// .litelt 布局（小端）：
// [magic "LTWT"][u16 ver][u8 endian=0xEE][u8 prec=0(f32)][u32 条目数]
// 每条目: [u32 nameLen][name][i64 rows][i64 cols][float 数据（Eigen 列主序）]
// load 要求名字与形状完全匹配，不匹配即失败——不允许静默跳过。
// 加载经 CreateFileMapping 映射后 memcpy（一次拷贝）；真零拷贝 Map 要求
// 张量本体即映射区，当前架构张量自持有内存，故降级拷贝并如实告知。
class WeightIO {
public:
    static bool save(const std::string& path, ParamRegistry<float>& reg,
                     const std::vector<ExtraTensor>& extras = {});
    static bool load(const std::string& path, ParamRegistry<float>& reg,
                     const std::vector<ExtraTensor>& extras = {});
};

}
