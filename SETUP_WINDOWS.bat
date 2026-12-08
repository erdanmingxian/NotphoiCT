@echo off
setlocal
cd /d "%~dp0"
py -3.12 -c "import sys" >nul 2>&1
if not errorlevel 1 goto launcher
python -c "import sys; assert sys.version_info >= (3,11)" >nul 2>&1
if not errorlevel 1 goto fallback
echo Can cai Python 3.12 64-bit. Sau do chay lai tep nay.
pause
exit /b 1
:launcher
py -3.12 bootstrap.py
goto finished
:fallback
python bootstrap.py
:finished
if errorlevel 1 (
  echo Cai dat that bai. Hay doc thong bao phia tren.
  pause
  exit /b 1
)
echo Da san sang. Mo DEMO_WINDOWS.bat de demo.
pause
