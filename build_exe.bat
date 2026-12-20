@echo off
REM Builds a portable folder dist\LiveFaceSwap\LiveFaceSwap.exe (run install.bat first).
REM Models are not bundled: they download on first start into dist\LiveFaceSwap\models.
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
%PY% -m pip install pyinstaller || exit /b 1
set EXTRA=
if exist ".venv\Lib\site-packages\nvidia" set EXTRA=--collect-all nvidia
%PY% -m PyInstaller --noconfirm --windowed --name LiveFaceSwap ^
    --collect-all onnxruntime --collect-all pyvirtualcam --collect-submodules websockets ^
    %EXTRA% launcher.py
echo.
echo Built: dist\LiveFaceSwap\LiveFaceSwap.exe
pause
