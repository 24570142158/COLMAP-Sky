@echo off
setlocal
cd /d "%~dp0"
call conda run --no-capture-output -n COLMAP python point_cloud_gui.py
if errorlevel 1 pause
