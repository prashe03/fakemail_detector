@echo off
cd /d "%~dp0"
echo Starting FakeMail Detector at http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
".\venv\Scripts\python.exe" server.py
pause
