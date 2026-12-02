<#
  Навчає RVC-модель голосу Стецька в Applio.
  Запуск з кореня репозиторію:
    powershell -ExecutionPolicy Bypass -File training\rvc\train_stetsko.ps1

  Що робить:
    1. Якщо датасету ще нема — збирає його з voice_data\stetsko\raw (scripts\prepare_voice_dataset.py)
    2. Applio: preprocess -> extract (rmvpe + contentvec) -> train -> index
    3. Копіює фінальну модель і index у backend\models\rvc\stetsko\

  Перервати можна Ctrl+C — повторний запуск ПРОДОВЖИТЬ навчання з останнього чекпоінта.
  Почати з нуля: -Fresh

  Параметри:
    -Epochs 200       скільки епох (для ~50 хв даних 150–250 достатньо; більше ≠ краще)
    -SaveEvery 20     як часто зберігати модель для порівняння на слух
    -BatchSize 0      0 = підібрати за обсягом відеопам'яті
#>
param(
    [string]$ApplioDir = "",
    [string]$ModelName = "stetsko",
    [int]$Epochs = 200,
    [int]$SaveEvery = 20,
    [int]$BatchSize = 0,
    [ValidateSet("32000", "40000", "48000")][string]$SampleRate = "40000",
    [switch]$Fresh
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
. (Join-Path $PSScriptRoot "_common.ps1") -ApplioDir $ApplioDir
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$VoiceDir = Join-Path $Repo "voice_data\stetsko"
$Dataset = Join-Path $VoiceDir "dataset\stetsko"
$Py = Join-Path $ApplioDir "env\python.exe"
$Logs = Join-Path $ApplioDir "logs\$ModelName"

function Step($text) { Write-Host "`n== $text" -ForegroundColor Cyan }
function Run([string[]]$argv) {
    & $Py @argv
    if ($LASTEXITCODE -ne 0) { throw "Помилка: python $($argv -join ' ')" }
}

if (-not (Test-Path $Py)) { throw "Applio не знайдено в $ApplioDir. Спершу: training\rvc\install_applio.ps1" }

# ── 1. Датасет ────────────────────────────────────────────────
if (-not (Test-Path $Dataset) -or -not (Get-ChildItem $Dataset -Filter *.wav -ErrorAction SilentlyContinue)) {
    $raw = Join-Path $VoiceDir "raw"
    if (-not (Get-ChildItem $raw -File -ErrorAction SilentlyContinue)) {
        throw "Нема записів у $raw. Поклади туди mp3 з Архіву ОУН (див. VOICE.md)."
    }
    Step "Збираю датасет з $raw"
    Run @("$Repo\scripts\prepare_voice_dataset.py", "--raw", $raw, "--out", (Join-Path $VoiceDir "dataset"),
          "--exclude", (Join-Path $VoiceDir "exclude.json"))
} else {
    $n = (Get-ChildItem $Dataset -Filter *.wav).Count
    Step "Датасет вже є: $n файлів ($Dataset)"
}

# ── 2. Batch size за VRAM ─────────────────────────────────────
if ($BatchSize -le 0) {
    $vram = 8192
    try { $vram = [int](nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | Select-Object -First 1) } catch {}
    $BatchSize = if ($vram -ge 20000) { 16 } elseif ($vram -ge 11000) { 12 } elseif ($vram -ge 7000) { 8 } else { 4 }
    Write-Host "VRAM ${vram} МБ -> batch size $BatchSize"
}

Push-Location $ApplioDir
try {
    # ── 3. Preprocess + extract (пропускаємо, якщо вже зроблено) ──
    $extracted = Join-Path $Logs "extracted"
    if ($Fresh -or -not (Test-Path $extracted) -or -not (Get-ChildItem $extracted -ErrorAction SilentlyContinue)) {
        Step "Preprocess"
        # Applio відкидає фрагменти довші за ~6.7 с, тому ріжемо на 3 с з перекриттям
        # (наші шматки 3–10 с як є -> у навчання потрапляє лише ~7% даних)
        if (Test-Path $Logs) { Remove-Item $Logs -Recurse -Force }
        Run @("core.py", "preprocess", "--model-name", $ModelName, "--dataset-path", $Dataset,
              "--sample-rate", $SampleRate, "--cpu-cores", [Environment]::ProcessorCount,
              "--cut-preprocess", "Simple", "--chunk-len", "3.0", "--overlap-len", "0.3", "--normalization-mode", "none")

        Step "Extract (висота тону rmvpe + ознаки contentvec)"
        Run @("core.py", "extract", "--model-name", $ModelName, "--sample-rate", $SampleRate,
              "--f0-method", "rmvpe", "--embedder-model", "contentvec", "--gpu", "0",
              "--cpu-cores", [Environment]::ProcessorCount)
    } else {
        Step "Preprocess/extract вже зроблені — пропускаю (-Fresh щоб перезробити)"
    }

    # ── 4. Train (наприкінці Applio сам будує index) ──────────────
    Step "Навчання: $Epochs епох, зберігаю кожні $SaveEvery. Прогрес: run-tensorboard.bat у $ApplioDir"
    $trainArgs = @("core.py", "train", "--model-name", $ModelName, "--sample-rate", $SampleRate,
                   "--total-epoch", $Epochs, "--save-every-epoch", $SaveEvery,
                   "--batch-size", $BatchSize, "--gpu", "0", "--index-algorithm", "Auto")
    if ($Fresh) { $trainArgs += "--cleanup" }
    Run $trainArgs

    if (-not (Test-Path (Join-Path $Logs "$ModelName.index"))) {
        Step "Будую index"
        Run @("core.py", "index", "--model-name", $ModelName, "--index-algorithm", "Auto")
    }
} finally {
    Pop-Location
}

# ── 5. Копіюємо фінальну модель у бекенд ─────────────────────
$weights = Get-ChildItem $Logs -Filter "${ModelName}_*e_*s.pth" |
    Sort-Object { [int]($_.Name -replace "^${ModelName}_(\d+)e_.*$", '$1') }
if (-not $weights) { throw "Не знайшов ${ModelName}_*e_*s.pth у $Logs" }
$final = $weights | Select-Object -Last 1
$dest = Join-Path $Repo "backend\models\rvc\$ModelName"
New-Item -ItemType Directory -Force $dest | Out-Null
Copy-Item $final.FullName (Join-Path $dest "$ModelName.pth") -Force
Copy-Item (Join-Path $Logs "$ModelName.index") (Join-Path $dest "$ModelName.index") -Force

Write-Host "`nГотово! Фінальна модель: $($final.Name) -> $dest" -ForegroundColor Green
Write-Host "Проміжні моделі для порівняння: $Logs"
Write-Host "Далі послухай: powershell -ExecutionPolicy Bypass -File training\rvc\test_stetsko.ps1"
