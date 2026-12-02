<#
  Проганяє тестові фрази українського TTS через RVC-моделі різних епох,
  щоб на слух вибрати найкращу.
  Запуск з кореня репозиторію:
    powershell -ExecutionPolicy Bypass -File training\rvc\test_stetsko.ps1

  Результат: voice_data\stetsko\rvc_tests\<епоха>e_pitch<N>_<фраза>.wav

  Параметри:
    -Inputs  wav-файли для перетворення (за замовчуванням test_*.wav з кореня репо — голоси ukrainian-tts)
    -Pitches зсув тону в півтонах. Стецько в записах ~150 Гц, Микита ~133 Гц -> +2 близько до оригіналу
    -Last    скільки останніх збережених епох порівнювати
    -Pick    номер епохи, яку скопіювати в backend\models\rvc\stetsko як робочу
#>
param(
    [string]$ApplioDir = "",
    [string]$ModelName = "stetsko",
    [string[]]$Inputs = @(),
    [int[]]$Pitches = @(0, 2),
    [int]$Last = 4,
    [int]$Pick = 0,
    [double]$IndexRate = 0.5
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
. (Join-Path $PSScriptRoot "_common.ps1") -ApplioDir $ApplioDir
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONUTF8 = "1"

$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Py = Join-Path $ApplioDir "env\python.exe"
$Logs = Join-Path $ApplioDir "logs\$ModelName"
$Index = Join-Path $Logs "$ModelName.index"
$Out = Join-Path $Repo "voice_data\stetsko\rvc_tests"
New-Item -ItemType Directory -Force $Out | Out-Null

$weights = Get-ChildItem $Logs -Filter "${ModelName}_*e_*s.pth" |
    ForEach-Object { [pscustomobject]@{ Epoch = [int]($_.Name -replace "^${ModelName}_(\d+)e_.*$", '$1'); File = $_ } } |
    Sort-Object Epoch
if (-not $weights) { throw "Нема навчених моделей у $Logs. Спершу train_stetsko.ps1" }

if ($Pick -gt 0) {
    $w = $weights | Where-Object Epoch -eq $Pick | Select-Object -First 1
    if (-not $w) { throw "Нема моделі епохи $Pick. Є: $($weights.Epoch -join ', ')" }
    $dest = Join-Path $Repo "backend\models\rvc\$ModelName"
    New-Item -ItemType Directory -Force $dest | Out-Null
    Copy-Item $w.File.FullName (Join-Path $dest "$ModelName.pth") -Force
    Copy-Item $Index (Join-Path $dest "$ModelName.index") -Force
    Write-Host "Епоху $Pick скопійовано в $dest" -ForegroundColor Green
    exit 0
}

if (-not $Inputs) { $Inputs = (Get-ChildItem $Repo -Filter "test_*.wav").FullName }
if (-not $Inputs) { throw "Нема вхідних wav. Передай -Inputs шлях1.wav,шлях2.wav" }
if (-not (Test-Path $Index)) { Write-Warning "Нема $Index — конвертую без index (гірше)"; $Index = "" }

$sel = $weights | Select-Object -Last $Last
Write-Host "Епохи: $($sel.Epoch -join ', ')  |  тон: $($Pitches -join ', ')  |  фраз: $($Inputs.Count)"

Push-Location $ApplioDir
try {
    foreach ($w in $sel) {
        foreach ($p in $Pitches) {
            foreach ($in in $Inputs) {
                $name = [IO.Path]::GetFileNameWithoutExtension($in)
                $dst = Join-Path $Out ("{0:D4}e_pitch{1}_{2}.wav" -f $w.Epoch, $p, $name)
                & $Py core.py infer --input-path $in --output-path $dst --pth-path $w.File.FullName `
                    --index-path $Index --pitch $p --f0-method rmvpe --index-rate $IndexRate --protect 0.33 | Out-Null
                if ($LASTEXITCODE -ne 0) { throw "infer впав на $name (епоха $($w.Epoch))" }
                Write-Host "  ✓ $([IO.Path]::GetFileName($dst))"
            }
        }
    }
} finally {
    Pop-Location
}

Write-Host "`nПослухай файли в $Out" -ForegroundColor Green
Write-Host "Найкращу епоху зроби робочою: test_stetsko.ps1 -Pick <епоха>"
