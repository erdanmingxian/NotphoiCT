@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Hay chay SETUP_WINDOWS.bat truoc.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -u run_pipeline.py --reextract
if errorlevel 1 (
  echo Huan luyen that bai. Hay xem thong bao phia tren.
  pause
  exit /b 1
)
echo Xem bang CSV/JSON trong results va hinh PNG trong results\figures
pause
