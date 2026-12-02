# Запуск фронтенду: правою кнопкою -> "Run with PowerShell" або з термінала: .\start_frontend.ps1
Set-Location -Path (Join-Path $PSScriptRoot "frontend")
if (-not (Test-Path "node_modules")) { npm install }
npm run dev
Read-Host "Фронтенд зупинено. Enter — закрити вікно"
