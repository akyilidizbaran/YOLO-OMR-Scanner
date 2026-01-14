@echo off
REM OMR Local - Development Server
REM Starts FastAPI server with hot reload on port 1001

echo Starting OMR Local server on http://localhost:1001
echo Press Ctrl+C to stop

cd /d %~dp0\..
uvicorn omr_local.app.main:app --reload --port 1001 --host 0.0.0.0
