@echo off
chcp 65001 >nul
cd /d "%~dp0..\.."
if not exist "%~dp0logs" mkdir "%~dp0logs"
powershell -NoProfile -ExecutionPolicy Bypass -Command "& '%~dp0install_applio.ps1' %* *>&1 | Tee-Object -FilePath '%~dp0logs\install.log'"
echo.
pause
