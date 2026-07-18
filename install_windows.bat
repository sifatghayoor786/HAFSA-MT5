@echo off
setlocal
cd /d %~dp0
py -3.11 -m venv .venv
if errorlevel 1 goto :error
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements-windows.txt
if not exist config.yaml copy config.example.yaml config.yaml
if not exist .env copy .env.example .env
echo.
echo Installation complete. Edit .env, then run: doctor.bat
pause
exit /b 0
:error
echo Installation failed. Install 64-bit Python 3.11 and try again.
pause
exit /b 1
