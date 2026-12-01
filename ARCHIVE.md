# LiteLT 历史快照（归档分支 archive/v2）

- **内容**：Efficient Attention Transformer（EAT）copy 任务实验版：线性注意力（FAVOR+）+ 稀疏注意力
  （滑窗 + 全局 token）+ 交叉注意力 + NAR（Mask-Predict）并行生成；含 AR/NAR 训练日志与配方诊断记录
  （`*.log`）、小权重 `data/*.litelt`
- **实测（见本分支 README）**：copy 任务留出 200 条，AR exact 0.795 / token 0.952；NAR exact 1.000
- **状态**：原样快照，不再维护；仅作历史留档
- **排除内容**：`build/`、`build-asan/`、`build-dbg/` 编译产物与 `third_party/`（Eigen 3.4.0，
  该版本需要，请自行放入 `third_party/eigen/`）；归档分支体积因此从 57.5MB 降到约 5MB
- **许可证**：整个仓库为 AGPL-3.0（见 `main` 分支的 `LICENSE`）；本分支为历史快照未改动