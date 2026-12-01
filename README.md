# LiteLT — Efficient Attention Transformer（EAT）

轻量级 Seq2Seq Transformer：线性注意力（FAVOR+，O(N)）+ 稀疏注意力（滑窗+全局token）
+ 交叉注意力 + 非自回归（Mask-Predict）并行生成，纯 C++20 实现，零 Python 依赖。

## 快速开始（Windows）

    .\scripts\run_all.ps1

Linux / Git Bash：

    ./scripts/run_all.sh

## 训练配方与实测结果

copy 任务（2000 条随机 4~16 token 序列，目标 = 源序列 + EOS），实测可用配方：

    .\build\Release\train_main.exe --data data/copy.bin --epochs 200 --steps 2000 --batch 16 `
      --d 64 --ff 128 --heads 2 --enc 2 --dec 2 `
      --lr 2e-3 --warmup 120 --feat 128 --dropout 0.0 --clip 1.0 `
      --out data/model.litelt

留出集（10%，200 条，贪心解码）结果：

| 模型 | exact_match | token_acc | 说明 |
|---|---|---|---|
| AR | 0.795 | 0.952 | `infer_main` 输入 `5 7 9 11 13` → 输出完全一致 |
| NAR | **1.000** | **1.000** | 同一配方加 `--nar`，Mask-Predict 解码，结尾正确输出 EOS |

训练 loss 3.97 → 0.09。NAR 模型须用 `--nar` 训练、`--nar` 推理；用 AR 模型跑 NAR 解码没有意义。

关键点：`feat` 32→128（FAVOR+ 特征数，copy 需要更尖锐的近似）、`dropout` 0、
`warmup` 120、`lr` 2e-3。300 步的小预算跑不出可用模型，cosine 会在学会之前就衰减完。

评测（不需要重新训练）：

    .\build\Release\train_main.exe --data data/copy.bin --model data/model.litelt --eval-only --eval-n 200

## 训练诊断

训练日志每 `logEvery` 步输出**当步实际 lr**、**裁剪前梯度范数**和是否被裁剪，
结束时汇总裁剪比例：

    epoch 1 step 160/3000 loss 3.6890 lr 1.50e-03 | grad_norm 1.887 [clipped]
    == grad stats: mean 3.927  max 35.310  clipped 1910/2000 (95.5%) ==

诊断旋钮：`--clip <float>`（默认 1.0）、`--dropout <float>`、`--feat <int>`。

### 配方诊断结论（copy 任务）

| 证据 | 数值 | 结论 |
|---|---|---|
| 旧日志打印 `sched.base` | 全程显示 3e-3，实际已衰减到 1e-4~1e-6 | "调 lr" 是盲调，先修日志 |
| clip 触发率（300 步，lr 3e-3） | 168/300 = 56% | lr 偏大，降一档 → 2e-3 |
| clip 触发率（2000 步，lr 2e-3） | 1910/2000 = 95.5%（范数 mean 3.9 / max 35） | 长尾大步长存在，但 clip=1 实测优于 clip=5 |
| feat 32 → 128 | exact_match 0.00 → 0.795 | FAVOR+ 近似精度是 copy 的关键 |
| dropout 0.1 → 0 | — | 17 万参数 toy 上 dropout 纯噪声 |
| warmup 40 → 120 | — | 小模型早期更稳 |

**止损门判定**：A 方案 2 轮达到 exact_match 0.795（门槛 30%），loss 0.09（门槛 1.5 以上判失败），
判定训练配方问题已排除，不转 B（重写 softmax 编码器）。

## 组件

| 模块 | 文件 |
|---|---|
| 张量 / AVX2 BLAS | include/litelt/tensor.h, ops.h |
| 模型 + 手写全反向传播 | src/model.cpp |
| BPE 分词器 | src/tokenizer.cpp |
| AdamW + warmup/cosine + clip | src/trainer.cpp |
| .litelt 二进制 / mmap | src/weight_io.cpp |
| KV Cache 增量推理 | src/infer.cpp |
| 数值梯度校验 | tests/grad_check.cpp |

## 生成路径

- **AR**：`train_main`（默认）→ `infer_main`（带 KV Cache）
- **NAR**：`train_main --nar` → `infer_main --nar`（Mask-Predict 并行解码）
  - 修过两个"永远不输出 EOS"的根因：
    1. 训练时 EOS 位置有 50% 概率被直接给出（copy 捷径），现强制置为 `<mask>`；
    2. `generate_nar` 推理时没传 `srcValid`，交叉注意力会去看源端 PAD，与训练分布不一致
       （这条是决定性的，只修第 1 条时 exact_match 仍只有 1.5%）。

## Windows 说明

- 构建：`cmake -B build -G "Visual Studio 17 2022" -A x64` 后 `cmake --build build --config Release`
- 权重加载用 `CreateFileMapping`/`MapViewOfFile`（NTFS 上为零拷贝映射；非 NTFS 由系统降级）
- 需要 MSVC v143 + C++20 + AVX2 的 CPU
