@echo off
setlocal EnableExtensions EnableDelayedExpansion

cd /d "%~dp0"

for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"`) do set "TIMESTAMP=%%i"
if "%TIMESTAMP%"=="" set "TIMESTAMP=manual"
set "LOG_FILE=setup_log_%TIMESTAMP%.txt"
echo [%date% %time%] Setup started > "%LOG_FILE%"

call :log "SYSTEM" "==================================================="
call :log "SYSTEM" "zkML Emotion Analysis Setup (Windows)"
call :log "SYSTEM" "==================================================="

where uv >nul 2>&1
if !ERRORLEVEL! equ 0 (
    call :log "SYSTEM" "Syncing environment via uv..."
    uv sync --frozen --no-build --extra fhe --extra zkp >> "%LOG_FILE%" 2>&1
    call :handle_error !ERRORLEVEL! "uv sync failed." "Verify Python >=3.12,<3.14 is available." || exit /b !ERRORLEVEL!
    set "PYTHON_BIN=.venv\Scripts\python.exe"
) else (
    where python >nul 2>&1
    call :handle_error !ERRORLEVEL! "Python was not found on PATH." "Install Python 3.12-3.13 or uv." || exit /b !ERRORLEVEL!
    if not exist ".venv" (
        call :log "SYSTEM" "Creating virtual environment in .venv..."
        python -m venv .venv >> "%LOG_FILE%" 2>&1
        call :handle_error !ERRORLEVEL! "Failed to create .venv." "Ensure Python venv support is installed." || exit /b !ERRORLEVEL!
    )
    set "PYTHON_BIN=.venv\Scripts\python.exe"
    call :log "SYSTEM" "Installing hash-verified wheels [fhe,zkp]..."
    "!PYTHON_BIN!" -m pip install --only-binary :all: --require-hashes -r requirements.txt >> "%LOG_FILE%" 2>&1
    call :handle_error !ERRORLEVEL! "Package installation failed." "Check %LOG_FILE% for pip output." || exit /b !ERRORLEVEL!
    set "PYTHONPATH=%~dp0src;%PYTHONPATH%"
)

call :log "SYSTEM" "Exporting head ONNX artifact..."
"%PYTHON_BIN%" -m zkml_emotion.cli export-model >> "%LOG_FILE%" 2>&1
call :handle_error !ERRORLEVEL! "Model export failed." "Check %LOG_FILE%." || exit /b !ERRORLEVEL!

"%PYTHON_BIN%" -m zkml_emotion.cli prepare-backend --check >nul 2>&1
if !ERRORLEVEL! neq 0 (
    call :log "SYSTEM" "Preparing active privacy backend..."
    "%PYTHON_BIN%" -m zkml_emotion.cli prepare-backend >> "%LOG_FILE%" 2>&1
    call :handle_error !ERRORLEVEL! "Backend preparation failed." "Check %LOG_FILE%." || exit /b !ERRORLEVEL!
) else (
    call :log "SYSTEM" "Privacy backend already prepared."
)

call :log "SUCCESS" "Starting web application bound to 127.0.0.1:5000"
"%PYTHON_BIN%" run_web_app.py
set "APP_EXIT=%ERRORLEVEL%"
if %APP_EXIT% neq 0 (
    call :log "ERROR" "Application exited with code %APP_EXIT%."
    exit /b %APP_EXIT%
)
exit /b 0

:log
set "level=%~1"
set "msg=%~2"
echo [%date% %time%] %level%: %msg%
echo [%date% %time%] %level%: %msg% >> "%LOG_FILE%"
goto :eof

:handle_error
set "code=%~1"
set "err_msg=%~2"
set "hint=%~3"
if "%code%" neq "0" (
    call :log "ERROR" "%err_msg%"
    if not "%hint%"=="" call :log "INFO" "%hint%"
    exit /b %code%
)
goto :eof
