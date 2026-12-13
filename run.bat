@echo off
TITLE AegisGuard Smart Surveillance System
COLOR 0B

echo =====================================================================
echo       AEGISGUARD - SMART SURVEILLANCE & INTRUSION DETECTION
echo =====================================================================
echo.

:: Check Python installation
python --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python was not found in your system PATH!
    echo Please install Python 3.8+ from https://www.python.org/
    echo Make sure to check the box "Add Python to PATH" during installation.
    echo.
    pause
    exit /b 1
)

echo [1/3] Python detected.
echo [2/3] Checking and installing dependencies from requirements.txt...
pip install -r requirements.txt
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [WARNING] Encountered an issue while installing requirements.
    echo Retrying with user flag...
    pip install -r requirements.txt --user
)

echo.
echo [3/3] Launching AegisGuard Surveillance Dashboard...
echo =====================================================================
python start.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Application stopped with an error code.
    pause
)
