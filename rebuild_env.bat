:: rebuild_env.bat
@echo off
setlocal
if exist .venv (
  echo Removing existing .venv...
  rmdir /s /q .venv
)
python -m venv .venv || goto :err
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip wheel setuptools || goto :err
pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0+cu124 torchvision==0.21.0+cu124 torchaudio==2.6.0+cu124 || goto :err
pip install -r requirements.txt || goto :err
python -c "import PySide6,torch;print('Environment OK')" || goto :err
echo Done.
goto :eof
:err
echo Build failed (%errorlevel%).
exit /b %errorlevel%