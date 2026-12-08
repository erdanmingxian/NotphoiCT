@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Hay chay SETUP_WINDOWS.bat truoc.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" demo_server.py
if errorlevel 1 echo Demo dung do loi. Hay xem thong bao phia tren.
pause
