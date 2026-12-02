# v1 验收证据（artifacts）

本目录是 LiteLT v1 全量训练与终验收的**原始输出**，只读留档，不参与构建。
模型权重本身（80MB）不进 git 历史，见 GitHub Releases（`v1.0` 附件 `model.litelt`）。

| 文件 | 内容 |
|---|---|
| `train_full.log` | 全量训练日志：9,996 步 / 35,743.3 s / 3.576 s/步 / 223.9 tok/s，val loss 5.6152 → 1.5637 |
| `final_eval.log` | 300 条测试集终验收：串角色 L1–L4 = **0/300**，EOS 收口 **100%**，空回复 0，平均长度 52.7B |
| `test_pred.tsv` | 300 条贪心预测（`idx / group / cat / family / eos / hex`），供 `detect_main --pred` 离线复核 |
| `diag_final.tsv` | 50 条 `idx / 输入 / 贪心输出` 的可读文本，供第 6 节 C 项「内容 10 条人工看」 |

## 复现这四条证据

```bash
pwsh -File scripts/build.ps1                       # 或 Linux: cmake -B build -DCMAKE_BUILD_TYPE=Release . && cmake --build build -j
./build/gen_data --budget 8000000 --train data/train.bin --test data/test.bin
./build/detect_main --selfcheck data/train.bin     # 必须 PASS
pwsh -File scripts/train_full.ps1                  # 8M token 全量（约 10h，2 线程）；脚本末尾自动跑终验收
```

## 验收口径（《接手文档》第 6 节，冻结）

- **A 串角色**：L1–L4 合计 0/300（硬验收）→ 实测 0/300 ✅
- **B 收口**：100% EOS，未收口 ≤1% 且逐条列因 → 实测 100%，未收口 0 ✅
- **C 内容**：10 条人工看，通顺、不离题（观察项，不要求正确）→ 角色正确、通顺度不足 ⚠️
- **D loss**：平滑下降无发散 → 无发散，但 1.2–3.3M token 有高 lr 鼓包，严格按「平滑下降」不通过 ❌
  （降因与下一轮建议见 `技术文档.md` §11.4）

> 证据生成环境：Windows 11 + MSVC 19.44（v143）+ Ninja Release，i7-7500U 2C4T / 8GB，
> `OMP_NUM_THREADS=2`，提交 `2c33414`（2026-12-01）。
