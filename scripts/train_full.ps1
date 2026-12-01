# 全量训练 + 终验收（接手文档 §4.7 冻结参数，勿改）。
#   8M token / batch 8 / lr 1e-3 / warmup 500 / cosine 全程 / 每 250K 存 checkpoint
#   本机实测：2 线程 OpenMP 最快（4 逻辑核里只有 2 个物理核，超线程反而慢 ~30%）
# 用法： pwsh -NoProfile -ExecutionPolicy Bypass -File scripts\train_full.ps1
#        pwsh ... -File scripts\train_full.ps1 -Tokens 200000 -Tag probe   # 短程探针
param(
  [long]$Tokens = 8000000,
  [int]$Batch = 8,
  [double]$Lr = 1e-3,
  [int]$Warmup = 500,
  [int]$LogEvery = 100,
  [long]$CkptEvery = 250000,
  [string]$Tag = 'full',
  [switch]$NoEval
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$env:OMP_NUM_THREADS = '2'

$out = "data\model_$Tag.litelt"
$log = "data\train_$Tag.log"
$ckptPrefix = "data\ckpt_$Tag"

Write-Host "=== train $Tag : $Tokens tokens, batch $Batch, lr $Lr, warmup $Warmup ==="
$t0 = Get-Date
& .\build\train_main.exe --data data\train.bin --tokens $Tokens --batch $Batch `
    --lr $Lr --warmup $Warmup --log $LogEvery --ckpt-every $CkptEvery `
    --ckpt-prefix $ckptPrefix --out $out 2>&1 | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { throw "training failed, exit $LASTEXITCODE" }
$el = (Get-Date) - $t0
Write-Host ("=== train done: {0:N1} min ===" -f $el.TotalMinutes)

if ($NoEval) { exit 0 }

# ---- 终验收（§6）：A 串角色 0/300  B 收口  C 内容人工看  D loss 曲线看 train log ----
Write-Host "=== final eval (300 test samples) ==="
& .\build\eval_main.exe --model $out --test data\test.bin --n 300 --out "data\test_pred_$Tag.tsv" `
    2>&1 | Tee-Object -FilePath "data\eval_$Tag.log"
Write-Host "=== diag (50 test samples, 输出种类 / logit0 跨输入差) ==="
& .\build\diag_main.exe --model $out --test data\test.bin --n 50 --out "data\diag_$Tag.tsv" `
    2>&1 | Tee-Object -FilePath "data\diag_$Tag.log"
Write-Host "=== artifacts: $out , $log , data\eval_$Tag.log , data\diag_$Tag.log ==="
