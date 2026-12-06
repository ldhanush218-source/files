@echo off
rem ------------------------------------------------------------
rem  Camera Check - tests every camera and camera method, checks
rem  the Windows camera settings and writes camera_report.txt.
rem ------------------------------------------------------------
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
title Camera Check - My Laboratory, My Home
echo.
echo   Camera Check - this takes up to 1-2 minutes. Please wait...
echo   (Close Zoom, Teams and the Camera app first.)
echo.

set "PY="
call :hasCv py -3.12
if not defined PY call :hasCv py -3.11
if not defined PY call :hasCv py -3.10
if not defined PY call :hasCv py -3
if not defined PY call :hasCv python
if not defined PY call :hasCv python3
if not defined PY (
  echo   OpenCV is not installed yet. Double-click Start My Lab.bat first,
  echo   let it install the libraries, then run Camera Check.bat again.
  pause
  exit /b 1
)

%PY% camera_check.py
echo.
echo   Done. The report is in camera_report.txt in this folder.
pause
exit /b 0

:hasCv
%* -c "import importlib.util as u,sys;sys.exit(u.find_spec('cv2') is None)" >nul 2>&1
if not errorlevel 1 set "PY=%*"
exit /b 0
