@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "BASELINE_PY=%~dp0..\YOLO-Master-baseline\.venv\Scripts\python.exe"
if not exist "%BASELINE_PY%" (
  echo ERROR: project-local Python was not found: %BASELINE_PY%
  exit /b 2
)
echo Running E3 admission Smoke with the deployed YOLO-Master environment...
"%BASELINE_PY%" scripts\run_e3_smoke.py --config configs\e3_smoke.yaml
exit /b %ERRORLEVEL%

