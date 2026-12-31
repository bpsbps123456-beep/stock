@echo off
setlocal
cd /d "%~dp0"
set PYTHONDONTWRITEBYTECODE=1
py -B data\derived\analysis\sector_etf_20261231\monitor.py --refresh --open
if errorlevel 1 pause
endlocal
