# LiteLT

## 环境要求
- Windows 10 1709+ / Windows 11（x64），CPU 须支持 AVX2
- Visual Studio 2022 + MSVC v143 + CMake ≥ 3.20（VS Installer 勾选 "C++ CMake tools"）
- Eigen 3.4.0 放至 third_party/eigen/（或 vcpkg install eigen3）
- 生成/运行一律 Release（Debug 下 OpenMP 极慢，Benchmark 数据无意义）

## 构建
    cmake -B build -G "Visual Studio 17 2022"
    cmake --build build --config Release
    ctest --testdir build -C Release --output-on-failure   # 20 项全 PASS 为达标

## 运行
    ./build/apps/Release/train_main    # 训练 copy 任务并保存 copytask.litelt
    ./build/apps/Release/gen_main       # 加载权重，三种生成路径对比
    ./build/apps/Release/bench_main     # 吞吐基准（含 KV cache 加速比）

## 已知设计约束
- 解码器自注意力固定 LinearAttention（causal）——AR 增量推理的前提
- 构造顺序决定 init 流的抽样顺序：加载权重做推理时，模型构造参数必须与训练时完全一致
- WeightIO 加载为 mmap 后单次 memcpy（非真零拷贝，格式与 Eigen 列主序严格一致）
- BPE 为简化实现：无 byte-level 映射、无 GPT-2 正则、JSON 解析仅支持扁平对象
- causal LinearAttention 前缀和缓存 O(N·F·D) 内存
