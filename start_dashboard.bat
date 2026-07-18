@echo off
cd /d %~dp0
call .venv\Scripts\activate
python -m app --config config.yaml dashboard
pause
