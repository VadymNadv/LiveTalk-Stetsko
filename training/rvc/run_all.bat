@echo off
chcp 65001 >nul
rem Повний цикл: встановлення Applio -> навчання голосу Стецька -> тестові записи.
rem Можна перезапускати: вже зроблені кроки пропускаються, навчання продовжується з чекпоінта.
cd /d "%~dp0..\.."
if not exist "%~dp0logs" mkdir "%~dp0logs"

echo ===== 1/3 Встановлення Applio =====
powershell -NoProfile -ExecutionPolicy Bypass -Command "& '%~dp0install_applio.ps1' *>&1 | Tee-Object -FilePath '%~dp0logs\install.log'; exit $LASTEXITCODE"
if not exist "%~d0\Applio\env\python.exe" goto :fail

echo ===== 2/3 Навчання (кілька годин) =====
powershell -NoProfile -ExecutionPolicy Bypass -Command "& '%~dp0train_stetsko.ps1' *>&1 | Tee-Object -FilePath '%~dp0logs\train.log'; if (-not $?) { exit 1 }"
if not exist "backend\models\rvc\stetsko\stetsko.pth" goto :fail

echo ===== 3/3 Тестові записи =====
powershell -NoProfile -ExecutionPolicy Bypass -Command "& '%~dp0test_stetsko.ps1' *>&1 | Tee-Object -FilePath '%~dp0logs\test.log'"

echo.
echo ГОТОВО. Послухай файли в voice_data\stetsko\rvc_tests
explorer "voice_data\stetsko\rvc_tests"
pause
exit /b 0

:fail
echo.
echo ПОМИЛКА - дивись лог у training\rvc\logs\
pause
exit /b 1
