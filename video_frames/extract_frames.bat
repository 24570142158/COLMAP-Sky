@echo off
setlocal DisableDelayedExpansion
if "%~1"=="" (
    echo Please drag one video file onto extract_frames.bat.
    pause
    exit /b 2
)
if not "%~2"=="" (
    echo Please drag one video file at a time.
    pause
    exit /b 2
)

where conda >nul 2>nul
if errorlevel 1 (
    echo Conda was not found. Install or initialize Anaconda/Miniconda, then retry.
    pause
    exit /b 1
)

call conda run --no-capture-output -n COLMAP python -B "%~dp0extract_frames.py" "%~f1" --output "%~dp0..\Screenshot\%~n1"
set "exit_code=%errorlevel%"
pause
exit /b %exit_code%
