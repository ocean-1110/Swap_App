@echo off
setlocal
cd /d "%~dp0"
title Live FaceSwap - install

where python >nul 2>nul
if errorlevel 1 (
    echo Python 3.10 - 3.12 is required. Get it from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH" during setup.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv .venv || goto :fail
)
set PY=.venv\Scripts\python.exe
%PY% -m pip install --upgrade pip || goto :fail

echo.
echo Which graphics card do you have?
echo   1 = NVIDIA  (GeForce / RTX)          - fastest
echo   2 = AMD or Intel  (DirectML)
echo   3 = No GPU  (CPU only, slow)
set GPU=
set /p GPU=Enter 1, 2 or 3 [1]:
if "%GPU%"=="" set GPU=1

%PY% -m pip install -r requirements.txt || goto :fail
%PY% -m pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime-directml >nul 2>nul
if "%GPU%"=="1" %PY% -m pip install -r requirements-cuda.txt || goto :fail
if "%GPU%"=="2" %PY% -m pip install onnxruntime-directml || goto :fail
if "%GPU%"=="3" %PY% -m pip install onnxruntime || goto :fail

echo.
%PY% -c "import onnxruntime as o; print('ONNX Runtime', o.__version__, 'providers:', o.get_available_providers())"
echo.
echo Done. Install OBS Studio (https://obsproject.com) once to get the "OBS Virtual Camera" driver,
echo then start the app with run.bat
pause
exit /b 0

:fail
echo.
echo Installation failed - see the messages above.
pause
exit /b 1
