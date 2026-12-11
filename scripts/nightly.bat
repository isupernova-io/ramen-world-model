@echo off
rem Nightly run for Windows Task Scheduler. Output goes to outputs\nightly_task.log.
cd /d "%~dp0.."
if not exist outputs mkdir outputs
set PYTHONIOENCODING=utf-8
".venv\Scripts\python.exe" scripts\nightly.py >> outputs\nightly_task.log 2>&1
exit /b %ERRORLEVEL%
