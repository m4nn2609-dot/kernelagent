@echo off
rem Starts kernelagent on this PC's GPU and opens it in your browser.
set "PY=%USERPROFILE%\.venvs\kernelagent\Scripts\python.exe"
if not exist "%PY%" (
  echo Python environment not found at %PY%
  echo See README.md, "Run it on your PC", to set it up.
  pause
  exit /b 1
)
cd /d "%~dp0"
"%PY%" -m kernelagent serve --open
pause
