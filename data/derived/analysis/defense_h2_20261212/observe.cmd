@echo off
setlocal
pushd "%~dp0"
if errorlevel 1 exit /b 1
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
py -B paper.py --record
if errorlevel 1 py -B paper.py
popd
pause
endlocal
