# Спільне для скриптів RVC: де лежить Applio і куди йдуть усі кеші.
# За замовчуванням — диск, на якому лежить цей репозиторій (не C:).
param([string]$ApplioDir)

if (-not $ApplioDir) {
    $ApplioDir = "$(Split-Path -Qualifier $PSScriptRoot)\Applio"
}
if ($ApplioDir -match '\s' -or $ApplioDir -match '[^\x00-\x7F]') {
    throw "Шлях '$ApplioDir' містить пробіли або кирилицю — Applio так не працює. Передай -ApplioDir, напр. D:\Applio"
}

# Усе, що інструменти за замовчуванням кладуть на C: (кеші pip/uv/conda, HuggingFace, torch, TEMP),
# перенаправляємо в <ApplioDir>\_cache
$Cache = Join-Path $ApplioDir "_cache"
$env:UV_CACHE_DIR = Join-Path $Cache "uv"
$env:PIP_CACHE_DIR = Join-Path $Cache "pip"
$env:CONDA_PKGS_DIRS = Join-Path $Cache "conda_pkgs"
$env:HF_HOME = Join-Path $Cache "huggingface"
$env:TORCH_HOME = Join-Path $Cache "torch"
$env:TEMP = Join-Path $Cache "tmp"
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:TEMP | Out-Null

$MinicondaDir = Join-Path $ApplioDir "_miniconda"
$env:PATH = "$ApplioDir;$env:PATH"  # ffmpeg.exe / ffprobe.exe з Applio
