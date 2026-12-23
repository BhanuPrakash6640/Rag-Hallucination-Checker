@echo off
title RAG Hallucination Checker
cd /d "%~dp0"
echo Starting... your browser will open in a few seconds.
echo Keep this window open. Press Ctrl+C to stop.
start "" /min powershell -NoProfile -Command "Start-Sleep 6; Start-Process http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost --server.port 8501 --server.headless true --browser.gatherUsageStats false
pause
