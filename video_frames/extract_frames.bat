@echo off
setlocal DisableDelayedExpansion
if "%~1"=="" (
    echo Drag one video file onto extract_frames.bat.
    pause
    exit /b 2
)
if not "%~2"=="" (
    echo Please drag one video file at a time.
    pause
    exit /b 2
)
call conda run --no-capture-output -n COLMAP python "%~dp0extract_frames.py" --new-output -- "%~f1"
set "exit_code=%errorlevel%"
pause
exit /b %exit_code%
