@echo off
echo ==========================================
echo Setup Python Virtual Environment
echo ==========================================
echo.
echo 1. Creating Virtual Environment at D:\GlaucomaAI_Env ...
python -m venv D:\GlaucomaAI_Env

echo.
echo 2. Activating Environment and installing libraries ...
call D:\GlaucomaAI_Env\Scripts\activate.bat

echo.
echo 3. Installing dependencies from backend\requirements.txt ...
cd "%~dp0backend"
python -m pip install --upgrade pip
pip install -r requirements.txt

echo.
echo 4. Installing Frontend dependencies (React/Vite) ...
cd "%~dp0frontend"
npm install

echo.
echo ==========================================
echo SETUP COMPLETE!
echo Environment tersimpan di: D:\GlaucomaAI_Env
echo.
echo Sekarang Anda bisa menjalankan aplikasi dengan klik 2x "run.bat"
echo ==========================================
pause
