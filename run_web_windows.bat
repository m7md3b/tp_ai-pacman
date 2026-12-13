@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Launching Pac-Man Adversarial Search Web GUI Visualizer...

where py >nul 2>&1
if %errorlevel%==0 (
    py -3 web_lab.py %*
    goto :done
)

where python >nul 2>&1
if %errorlevel%==0 (
    python web_lab.py %*
    goto :done
)

where python3 >nul 2>&1
if %errorlevel%==0 (
    python3 web_lab.py %*
    goto :done
)

echo [ERROR] Python 3 was not found in PATH.
echo Please install Python 3 from https://www.python.org/downloads/
echo and check "Add python.exe to PATH" during installation.

:done
echo.
pause
