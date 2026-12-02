@echo off
setlocal
set "PC_PYTHON=%~dp0..\..\.venv\Scripts\python.exe"
if not exist "%PC_PYTHON%" (
  echo Prepara un entorno Python 3.11 siguiendo documentacion/PC.md.
  pause
  exit /b 1
)
"%PC_PYTHON%" "%~dp0..\codigo\iniciar.py" %*
if errorlevel 1 pause
