# Windows 端到端脚本（等价于 run_all.sh）
# 实测结果（本机）：AR exact_match ~0.80 / token_acc ~0.95；NAR exact_match 1.00 / token_acc 1.00
# 用法：.\scripts\run_all.ps1            # 训练 AR + NAR（约 8-12 分钟）
#       .\scripts\run_all.ps1 -SkipNar   # 只训 AR（约 4-6 分钟）
param([switch]$SkipNar)

$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

New-Item -ItemType Directory -Force -Path data | Out-Null

$cmake = 'cmake'
& $cmake -S . -B build -G 'Visual Studio 17 2022' -A x64
if ($LASTEXITCODE -ne 0) { throw 'configure failed' }
& $cmake --build build --config Release
if ($LASTEXITCODE -ne 0) { throw 'build failed' }

$bin = Join-Path (Get-Location) 'build/Release'
& "$bin/gen_data.exe" 2000 60 4 16 data/copy.bin
if ($LASTEXITCODE -ne 0) { throw 'gen_data failed' }

$recipe = @('--data','data/copy.bin','--epochs','200','--steps','2000','--batch','16',
            '--d','64','--ff','128','--heads','2','--enc','2','--dec','2',
            '--lr','2e-3','--warmup','120','--feat','128','--dropout','0.0','--clip','1.0')

Write-Host '--- 训练 AR ---'
& "$bin/train_main.exe" @recipe --out data/model.litelt
if ($LASTEXITCODE -ne 0) { throw 'train AR failed' }
& "$bin/train_main.exe" --data data/copy.bin --model data/model.litelt --eval-only --eval-n 200
& "$bin/infer_main.exe" --model data/model.litelt --input '5 7 9 11 13'

if (-not $SkipNar) {
  Write-Host '--- 训练 NAR ---'
  & "$bin/train_main.exe" @recipe --nar --out data/model_nar.litelt
  if ($LASTEXITCODE -ne 0) { throw 'train NAR failed' }
  & "$bin/train_main.exe" --data data/copy.bin --model data/model_nar.litelt --eval-only --nar --eval-n 200
  & "$bin/infer_main.exe" --model data/model_nar.litelt --input '5 7 9 11 13' --nar
}

& "$bin/bench_main.exe" data/model.litelt
& "$bin/grad_check.exe"
