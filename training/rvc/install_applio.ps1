<#
  Встановлює Applio (RVC) для навчання голосу. Один раз.
  Запуск з кореня репозиторію:
    powershell -ExecutionPolicy Bypass -File training\rvc\install_applio.ps1

  Усе ставиться на диск, де лежить репозиторій (напр. G:\Applio), разом з Miniconda і кешами —
  на диск C: нічого великого не пишеться.
  Параметри:
    -ApplioDir D:\Applio   інша папка (без пробілів і кирилиці у шляху!)
    -Version   3.7.1       перевірена версія Applio (скрипти написані під її CLI)
#>
param(
    [string]$ApplioDir = "",
    [string]$Version = "3.7.1"
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONUNBUFFERED = "1"
. (Join-Path $PSScriptRoot "_common.ps1") -ApplioDir $ApplioDir

Write-Host "== Папка встановлення: $ApplioDir" -ForegroundColor Cyan
$drive = (Split-Path -Qualifier $ApplioDir).TrimEnd(':')
$free = [math]::Round((Get-PSDrive $drive).Free / 1GB)
Write-Host "   Вільно на ${drive}: $free ГБ (треба ~20 ГБ)"
if ($free -lt 20) { Write-Warning "Може не вистачити місця" }

Write-Host "== Відеокарта" -ForegroundColor Cyan
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
} else {
    Write-Warning "nvidia-smi не знайдено. Потрібна відеокарта NVIDIA і свіжий драйвер — без GPU навчання займе дні."
}

if (Test-Path (Join-Path $ApplioDir "core.py")) {
    Write-Host "== Applio вже є в $ApplioDir" -ForegroundColor Cyan
} else {
    Write-Host "== Завантажую Applio $Version" -ForegroundColor Cyan
    $zip = Join-Path $env:TEMP "applio-$Version.zip"
    $tmp = Join-Path $env:TEMP "applio-extract"
    Invoke-WebRequest "https://github.com/IAHispano/Applio/archive/refs/tags/$Version.zip" -OutFile $zip
    if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
    Expand-Archive $zip -DestinationPath $tmp
    # $ApplioDir уже існує (там _cache) — переносимо вміст, а не саму папку
    Get-ChildItem (Join-Path $tmp "Applio-$Version") -Force | Move-Item -Destination $ApplioDir
    Remove-Item $zip, $tmp -Recurse -Force
}

Push-Location $ApplioDir
try {
    # Інсталятор Applio жорстко ставить Miniconda в %UserProfile% (диск C:) — переносимо поруч з Applio
    $bat = Get-Content "run-install.bat" -Raw
    $patched = $bat.Replace('%UserProfile%\Miniconda3', $MinicondaDir)
    if ($patched -ne $bat) {
        Set-Content "run-install.bat" $patched -Encoding ASCII -NoNewline
        Write-Host "   Miniconda буде в $MinicondaDir"
    }

    if (-not (Test-Path "env\python.exe")) {
        Write-Host "== Встановлюю залежності (Miniconda + PyTorch CUDA, ~10 ГБ, 10–30 хв)" -ForegroundColor Cyan
        cmd /c "run-install.bat < nul"
        if (-not (Test-Path "env\python.exe")) { throw "run-install.bat не створив env\python.exe — дивись помилки вище" }
    }

    Write-Host "== Завантажую попередньо навчені моделі (pretrained, rmvpe, contentvec, ffmpeg)" -ForegroundColor Cyan
    & .\env\python.exe core.py prerequisites
    if ($LASTEXITCODE -ne 0) { throw "core.py prerequisites завершився з помилкою" }

    Write-Host "== Перевірка CUDA" -ForegroundColor Cyan
    & .\env\python.exe -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
} finally {
    Pop-Location
}

Write-Host "`nГотово. Applio: $ApplioDir" -ForegroundColor Green
Write-Host "Далі: powershell -ExecutionPolicy Bypass -File training\rvc\train_stetsko.ps1"
