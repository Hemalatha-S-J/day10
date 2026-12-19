@echo off
cd /d C:\HemalathaGPT
start http://127.0.0.1:8000
python -m uvicorn main:app
pause