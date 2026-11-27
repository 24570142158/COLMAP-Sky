@echo off
setlocal
cd /d "%~dp0"

where conda >nul 2>nul
if errorlevel 1 goto conda_not_found

call conda run --no-capture-output -n COLMAP python -B "%~dp0point_cloud_gui.py" %*
set "exit_code=%errorlevel%"
if not "%exit_code%"=="0" goto launch_error
exit /b 0

:conda_not_found
echo.
echo Conda was not found. Install or initialize Anaconda/Miniconda, then retry.
echo.
pause
exit /b 1

:launch_error
echo.
echo Could not start the application using Conda environment COLMAP.
echo Confirm that the COLMAP environment exists and includes Python with Tkinter.
echo.
pause
exit /b %exit_code%
