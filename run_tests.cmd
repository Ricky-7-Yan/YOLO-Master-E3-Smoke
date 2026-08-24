@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "BASELINE_PY=%~dp0..\YOLO-Master-baseline\.venv\Scripts\python.exe"
"%BASELINE_PY%" -m pytest -q tests
exit /b %ERRORLEVEL%
