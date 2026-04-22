@echo off
REM Gunshot Localization System - quick launcher for Windows
REM Usage:
REM   start_system.bat          :: launch the web demo UI
REM   start_system.bat cli      :: run 5 simulated shots in the terminal
REM   start_system.bat live     :: attempt live capture (needs 8-ch hardware)

cd /d "%~dp0"

if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)

if "%1"=="" goto web
if /I "%1"=="web" goto web
if /I "%1"=="cli" goto cli
if /I "%1"=="live" goto live
echo Unknown mode: %1  (use: web ^| cli ^| live)
exit /b 1

:web
python web_app.py
goto end

:cli
python main.py --simulate --runs 5 --snr-db 35
goto end

:live
python main.py --live --mic_config config\mic_positions.json
goto end

:end
pause
