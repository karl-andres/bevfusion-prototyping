@echo off
rem One-step setup for the ROS 2 dev container. Runs setup.ps1 next to this file.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
pause
