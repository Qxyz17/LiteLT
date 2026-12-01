# LiteLT — Efficient Attention Transformer（EAT）

轻量级 Seq2Seq Transformer：线性注意力（FAVOR+，O(N)）+ 稀疏注意力（滑窗 + 全局 token）
+ 交叉注意力 + 非自回归（Mask-Predict）并行生成，纯 C++20 实现，零 Python 依赖，AVX2 + OpenMP。

## 构建与运行

    ./scripts/run_all.sh                          # 编译 + 造数据 + 训练 AR/NAR + 评测 + 推理 + 吞吐 + 梯度校验
    STEPS=800 BATCH=16 ./scripts/run_all.sh       # 冒烟（约 2 分钟，效果会差很多）

单独跑：

    cmake -B build -DCMAKE_BUILD_TYPE=Release . && cmake --build build -j
    ./build/gen_data 2000 60 4 16 data/copy.bin
    ./build/train_main --data data/copy.bin --steps 4000 --batch 32 --lr 2e-3 --warmup 120 --out data/model_ar.litelt
    ./build/train_main --data data/copy.bin --nar --steps 4000 --batch 32 --lr 2e-3 --warmup 120 --out data/model_nar.litelt
    ./build/eval_main  --model data/model_ar.litelt  --n 200 --ar
    ./build/eval_main  --model data/model_nar.litelt --n 200 --nar --rounds 2
    ./build/infer_main --model data/model_ar.litelt  --input "8 12 20 33 41 55"
    ./build/infer_main --model data/model_nar.litelt --input "8 12 20 33 41 55" --nar
    ./build/bench_main data/model_ar.litelt

## 组件

| 模块 | 文件 |
|---|---|
| 张量 / RNG / AVX2 BLAS | `include/litelt/tensor.h`、`ops.h`、`src/ops.cpp` |
| 模型 + 手写全反向传播 | `src/model.cpp` |
| BPE 分词器 | `src/tokenizer.cpp` |
| AdamW + warmup/cosine + 梯度裁剪 | `src/trainer.cpp` |
| `.litelt` 二进制 / mmap 加载 | `src/weight_io.cpp` |
| KV Cache 增量推理 | `src/infer.cpp` |
| 数值梯度校验 | `tests/grad_check.cpp` |
| copy 任务评测 | `apps/eval_main.cpp` |

## 实测（copy 任务，200 条留出样本，词表 60）

| 模式 | 训练步数 | 整句完全匹配 | 逐 token 准确率 |
|---|---|---|---|
| AR（KV Cache 贪心解码） | 7000 | 100.0% | 100.0% |
| NAR（Mask-Predict，2 轮） | 3500 | 100.0% | 100.0% |

- 模型规模：175,548 参数，`.litelt` 权重 688 KB
- 梯度校验：282 个探针，45 个有效量级探针最大相对误差 2.6%（阈值 5%）
- batch=1、单机 CPU（2 核，AVX2 + OpenMP）解码吞吐约 15k–19k tok/s

AR 在 4000 步时只有 66.5%，7000 步才到 100%——copy 任务是恒等映射，AR 靠前缀滚动，错一个 token 整句就废，
本质是训练量问题；NAR 因为训练时随机遮蔽、输入里本来就有约一半答案，收敛快得多。
若只求跑通，`STEPS_AR=800` 也能看到 loss 明显下降，只是指标上不去。

## FAVOR+ 缩放消融（`LITELT_LEGACY_PHI`）

`src/model.cpp` 的线性注意力特征默认带 `1/√dh` 缩放：`φ(x)=exp(w·x/√dh − ‖x‖²/(2dh))/√m`，
与解码器 softmax 的 `exp(q·k/√dh)` 一致。编译时加 `-DLITELT_LEGACY_PHI=1` 可复现无缩放旧实现。
同一份数据、同一组超参（batch 32、lr 2e-3、warmup 120）、只改缩放，AR 贪心解码结果（200 条留出样本）：

| 步数 | 无缩放 exact / token | 有缩放 exact / token |
|---|---|---|
| 2500 | 40.0% / 80.9% | 48.0% / 80.5% |
| 4000 | 72.0% / 90.5% | 66.5% / 88.9% |
| 7000 | — | 100.0% / 100.0% |

**结论：在同等 4000 步下两者相差 5.5 个点（200 样本下约 1.6 个标准误），不显著；缩放不是指标提升的来源。**
保留缩放版的理由是数值正确性——无缩放时 `‖x‖²≈dh` 会让指数项落到 `e^-16`，整行 φ 被分母里的 `1e-6` 吃掉，
线性注意力退化成常数偏移，且近似的核与解码器不一致；它属于“迟早要修”的隐患，而不是当前任务的性能瓶颈。

NAR 通路用的是**有缩放**版本（`data/model_nar.litelt`，3500 步），同样是 100%；把它放到无缩放编译版下评测掉到 97.0%/99.4%，
说明权重确实是在有缩放的核上训出来的，也说明 NAR 对这点数值差异不敏感。

> 备注：早前记录过一次“无缩放 0% / 3.9%”，那是用有缩放的编译版去评测无缩放训练的模型（核不匹配）导致的错误数字，
> 正确配对后是 40.0% / 80.9%，已按此更正。

## 相对原始设计修掉的问题

1. `RNG::uniform()` 归一化用了 `1/2^20`，实际返回 `[0,16)` 而非 `[0,1)`——导致 `randint` 生成的 id 越界
   （`BAD yid=171`，堆越界），dropout 也会丢掉约 94% 的激活。改为 `1/2^24`。
2. 交叉注意力反向把 `(B*H,T,dh)` 的逐头张量直接喂给 `linb_bwd`（它按 `(B,T,d)` 解析），
   越界读取并算错 `Co/bco/Cv/bcq` 的梯度。改成对合并后的 `(B,T,d)` 求导再 `split_heads`。
3. FAVOR+ 特征缺 `1/√dh` 缩放：指数项在 `‖x‖²≈dh` 时是 `e^-16` 量级，整行 φ 被分母里的 `1e-6` 吃掉，
   线性注意力实际退化成常数偏移，且近似的核与解码器 softmax 的 `exp(q·k/√dh)` 不一致。
   修复后指标差异不显著（见上节消融），属于数值正确性修复而非性能修复。
4. NAR 推理调用 `decode_parallel` 时没传 `srcValid`，交叉注意力把 64 个位置里 57 个 PAD 也算进去
   （训练时是屏蔽的），末位 EOS 直接预测错。补上后 NAR 从 8% 提升到 100%。
5. 编译期问题：`ops.cpp` 缺 `<immintrin.h>`；`lin_fwd` 引用了不存在的 `Param::b`；
   `EncCache& C = cache ? (*cache)[i] : EncCache{}` 绑定右值；`decode_parallel` 里重复且原地写的一次 LN；
   `backward_dec` 里一行 `std::memcpy(dyh.d ? nullptr : nullptr, ...)`；`linb_bwd/ln_bwd` 形参 const 却写梯度；
   `trainer.cpp` 缺 `<random>/<cmath>`，`infer.cpp` 缺 `<cstring>`。
6. `grad_check` 多次前向共用同一个 RNG，NAR 的随机遮蔽每次都不同，数值梯度不可比——改为每次评估重置种子；
   判据改成「大梯度看相对误差、小梯度看绝对误差」，避免 f32 有限差分噪声误报。
7. `Trainer::run` 日志打印的是 `sched.base` 而不是当步真实学习率，cosine 后半程会严重误导调参。

## 已知限制

- 编码器 FAVOR+ 的随机特征 `feat` 是固定随机数，不参与训练（原设计如此），只影响近似质量。
- 稀疏注意力用固定栈数组 `s[512]/dp[512]`，`window + n_global` 超过 512 会溢出，长序列需要改成动态分配。
- `WeightIO::load` 用「析构 + placement new」重建模型，调用方必须先 `read_cfg` 再用同一配置构造对象。
- BPE 分词器只在可见 ASCII 上训练，中文语料需要先扩字符表。
