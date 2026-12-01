#!/usr/bin/env bash
# LiteLT v1 端到端（Linux/GCC；Windows 用 scripts\build.ps1 + scripts\train_full.ps1）
# 顺序：编译 → 造数据 → 检测器自验证 → 正确性测试 → 冒烟 → 评测
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p data
cmake -B build -DCMAKE_BUILD_TYPE=Release . && cmake --build build -j"$(nproc)"

./build/gen_data --budget 8000000 --train data/train.bin --test data/test.bin
./build/detect_main --selfcheck data/train.bin        # 必须先 PASS
(cd build && ctest --output-on-failure)              # grad_check / mask_check / layout_check

# 结构冒烟：300K token，恒定 lr（短程试跑必须恒定 lr）
OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" ./build/train_main \
  --data data/train.bin --tokens 300000 --batch 8 --lr 1e-3 --warmup 100 \
  --log 20 --ckpt-every 250000 --ckpt-prefix data/smoke_ckpt \
  --out data/model_smoke.litelt --const-lr

./build/eval_main --model data/model_smoke.litelt --test data/test.bin --out data/test_pred.tsv
./build/diag_main --model data/model_smoke.litelt --test data/test.bin --n 20
