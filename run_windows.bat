@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (
    py -3 pacman_sim.py %*
    goto :done
)

where python >nul 2>nul
if %errorlevel%==0 (
    python pacman_sim.py %*
    goto :done
)

where python3 >nul 2>nul
if %errorlevel%==0 (
    python3 pacman_sim.py %*
    goto :done
)

echo [ERROR] Python 3 was not found in PATH.
echo Install Python 3 from https://www.python.org/downloads/ and check "Add python.exe to PATH".

:done
echo.
pause
endlocal
