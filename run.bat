@echo off
echo Starting GlaucomaAI Backend (FastAPI)...
start cmd /k "call D:\GlaucomaAI_Env\Scripts\activate.bat && cd "%~dp0backend" && uvicorn main:app --host 0.0.0.0 --port 8000"

echo Starting GlaucomaAI Frontend (React/Vite)...
start cmd /k "cd "%~dp0frontend" && npm run dev"

echo Both servers are starting in new windows.
echo - Backend API will be available at http://localhost:8000
echo - Frontend UI will be available at http://localhost:5173
echo.
echo Please wait a few seconds for the Vite server to start, then open http://localhost:5173 in your browser.
pause
