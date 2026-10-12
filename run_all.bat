@echo off
REM Run the full ICSI project with one command on Windows.
cd /d "%~dp0"
echo Installing Python dependencies...
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo Dependency installation had issues; continuing startup.
    echo( Note: Some packages such as faiss-cpu can fail to install on Windows.
    echo( If the server misbehaves, run python -m pip install -r requirements.txt manually or install problematic packages separately.
)
echo.
echo Starting ICSI dashboard at http://127.0.0.1:8000/
echo Open that URL in your browser after the server finishes loading.
echo.
python -m uvicorn icsi.api_gateway:app --reload --port 8000
