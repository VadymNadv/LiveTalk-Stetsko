# Запуск бекенду: правою кнопкою -> "Run with PowerShell" або з термінала: .\start_backend.ps1
# Кеші моделей — на диску G: (не на C:)
$env:HF_HOME = "G:\AI_cache\hf"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:PIP_CACHE_DIR = "G:\AI_cache\pip"

Set-Location -Path (Join-Path $PSScriptRoot "backend")
$py = Join-Path (Get-Location) "venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "Нема backend\venv. Створи його: див. SETUP.md, крок 2" -ForegroundColor Red
    Read-Host "Enter — вийти"; exit 1
}
& $py main.py
Read-Host "Бекенд зупинено. Enter — закрити вікно"
