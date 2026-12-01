#!/usr/bin/env bash
# 实测：AR exact_match ~0.80 / token_acc ~0.95；NAR exact_match 1.00 / token_acc 1.00
set -e
mkdir -p data build
cmake -B build -DCMAKE_BUILD_TYPE=Release . && cmake --build build -j

./build/gen_data 2000 60 4 16 data/copy.bin

RECIPE="--data data/copy.bin --epochs 200 --steps 2000 --batch 16 --d 64 --ff 128 --heads 2 --enc 2 --dec 2 --lr 2e-3 --warmup 120 --feat 128 --dropout 0.0 --clip 1.0"

echo "--- train AR ---"
./build/train_main $RECIPE --out data/model.litelt
./build/train_main --data data/copy.bin --model data/model.litelt --eval-only --eval-n 200
./build/infer_main --model data/model.litelt --input "5 7 9 11 13"

echo "--- train NAR ---"
./build/train_main $RECIPE --nar --out data/model_nar.litelt
./build/train_main --data data/copy.bin --model data/model_nar.litelt --eval-only --nar --eval-n 200
./build/infer_main --model data/model_nar.litelt --input "5 7 9 11 13" --nar

./build/bench_main data/model.litelt
./build/grad_check
