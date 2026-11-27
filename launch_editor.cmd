@echo off
cd /d "%~dp0"
python -m capsule_cbf.editor --config configs/capsules.json
if errorlevel 1 pause
