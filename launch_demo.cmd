@echo off
cd /d "%~dp0"
python -m capsule_cbf.demo
if errorlevel 1 pause
