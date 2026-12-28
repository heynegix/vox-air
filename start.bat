@echo off
rem Starts VOX Air. Installs it first when it is new or has been updated.
chcp 65001 >nul
cd /d "%~dp0"
fc /b setup\requirements.txt .venv\ready >nul 2>&1
if errorlevel 1 (
  powershell -NoProfile -ExecutionPolicy Bypass -File setup\install.ps1
  if errorlevel 1 (
    pause
    exit /b 1
  )
)
.venv\Scripts\python.exe -m voxair %*
if errorlevel 1 pause
