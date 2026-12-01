# LiteLT 历史快照（归档分支 archive/v3）

- **内容**：Efficient Attention Transformer（EAT）收敛版：补齐 FAVOR+ 的 1/√dh 缩放并做了消融、
  修掉 NAR「永远不输出 EOS」的两个根因、修 grad_check 的 RNG 复用问题；含 copy 任务权重
  `data/model_ar.litelt`、`data/model_nar.litelt` 与 `data/copy.bin`
- **实测（见本分支 README）**：175,548 参数；copy 任务留出 200 条 AR/NAR 均 exact 100%；
  梯度校验 282 探针、有效量级探针最大相对误差 2.6%（阈值 5%）
- **状态**：原样快照，不再维护；仅作历史留档
- **排除内容**：`build/` 编译产物与根目录杂项对象文件
- **许可证**：整个仓库为 AGPL-3.0（见 `main` 分支的 `LICENSE`）；本分支为历史快照未改动