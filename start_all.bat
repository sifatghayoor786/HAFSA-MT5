@echo off
cd /d %~dp0
start "AETHER Engine" cmd /k "call .venv\Scripts\activate && python -m app --config config.yaml run"
start "AETHER Dashboard" cmd /k "call .venv\Scripts\activate && python -m app --config config.yaml dashboard"
timeout /t 5 >nul
start http://127.0.0.1:8000
