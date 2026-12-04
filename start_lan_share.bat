@echo off
cd /d "%~dp0"
echo Starting FakeMail Detector for local + Wi-Fi sharing...
".\venv\Scripts\python.exe" server.py --lan
pause
