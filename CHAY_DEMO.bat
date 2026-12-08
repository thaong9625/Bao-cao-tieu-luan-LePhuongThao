@echo off
chcp 65001 >nul
echo Dang kiem tra va cai dat thu vien can thiet...
py -m pip install -q -r requirements.txt
echo Dang mo trinh duyet Web Demo...
start http://127.0.0.1:5000
py app.py
pause