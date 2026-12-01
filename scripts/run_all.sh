#!/usr/bin/env bash
# 端到端：编译 → 造数据 → 训练 AR / NAR → 评测 → 推理 → 吞吐 → 梯度校验
set -e
cd "$(dirname "$0")/.."

# 步数可用环境变量覆盖；默认值是能学满 copy 任务的量级（2 核约 30 分钟）
STEPS_AR=${STEPS_AR:-7000}
STEPS_NAR=${STEPS_NAR:-4000}
BATCH=${BATCH:-32}
LR=${LR:-2e-3}

mkdir -p data build
cmake -B build -DCMAKE_BUILD_TYPE=Release .
cmake --build build -j"$(nproc)"

./build/gen_data 2000 60 4 16 data/copy.bin

echo "=== [1/6] AR 训练（${STEPS_AR} 步） ==="
./build/train_main --data data/copy.bin --epochs 300 --steps "$STEPS_AR" --batch "$BATCH" \
  --lr "$LR" --warmup 150 --logEvery 500 --out data/model_ar.litelt

echo "=== [2/6] NAR 训练（${STEPS_NAR} 步） ==="
./build/train_main --data data/copy.bin --nar --epochs 200 --steps "$STEPS_NAR" --batch "$BATCH" \
  --lr "$LR" --warmup 120 --logEvery 500 --out data/model_nar.litelt

echo "=== [3/6] 评测 ==="
./build/eval_main --model data/model_ar.litelt --n 200 --ar
./build/eval_main --model data/model_nar.litelt --n 200 --nar --rounds 2

echo "=== [4/6] 推理示例 ==="
./build/infer_main --model data/model_ar.litelt --input "8 12 20 33 41 55"
./build/infer_main --model data/model_nar.litelt --input "8 12 20 33 41 55" --nar

echo "=== [5/6] 吞吐 ==="
./build/bench_main data/model_ar.litelt

echo "=== [6/6] 梯度校验 ==="
./build/grad_check
