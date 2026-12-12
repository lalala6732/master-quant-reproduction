@echo off
setlocal
cd /d "%~dp0"
set "PROJ=%CD%"
set "LOG=%~dp0jupyter_log.txt"

set "JUPYTER_RUNTIME_DIR=%~dp0.tmp\jupyter_runtime"
set "JUPYTER_DATA_DIR=%~dp0.tmp\jupyter_data"
set "JUPYTER_CONFIG_DIR=%~dp0.tmp\jupyter_cfg"
if not exist "%JUPYTER_RUNTIME_DIR%" mkdir "%JUPYTER_RUNTIME_DIR%"
if not exist "%JUPYTER_DATA_DIR%" mkdir "%JUPYTER_DATA_DIR%"
if not exist "%JUPYTER_CONFIG_DIR%" mkdir "%JUPYTER_CONFIG_DIR%"

break > "%LOG%"

echo ==========================================================
echo  Project dir : %PROJ%
echo  URL         : http://localhost:8893/lab
echo  Log file    : %LOG%
echo.
echo  KEEP THIS WINDOW OPEN. Closing it stops the server.
echo ==========================================================
echo.

"D:\Anaconda3\envs\qlib_course\Scripts\jupyter-lab.exe" --notebook-dir="%PROJ%" --port=8893 >> "%LOG%" 2>&1

echo.
echo ==== server exited, code = %ERRORLEVEL% ====
echo Check log: %LOG%
pause
