@echo off
cd /d "%~dp0.."
.\.venv\Scripts\python.exe scripts\update_qqq_history.py --csv data\QQQ_minutes.csv --symbol QQQ --period 8d --backup
