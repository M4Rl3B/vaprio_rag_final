@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Vytvaram virtualne prostredie Python...
    where py >nul 2>&1
    if errorlevel 1 (
      echo Nenajdeny Python launcher. Nainstaluj Python 3.10 az 3.12 a zaskrtni PATH.
      pause
      exit /b 1
    )
    py -3 -m venv .venv
    if errorlevel 1 (
      echo Nepodarilo sa vytvorit prostredie. Skontroluj Python.
      pause
      exit /b 1
    )
)
if not exist ".venv\.packages_ready" (
    echo Pri prvom spusteni instalujem potrebne baliky...
    ".venv\Scripts\python.exe" -m pip install -r "instalacia\requirements.txt"
    if errorlevel 1 (
        echo Instalacia zlyhala. Skontroluj internet a Python 3.10 az 3.12.
        pause
        exit /b 1
    )
    echo OK>".venv\.packages_ready"
)
echo Otvaram RAG aplikaciu v prehliadaci...
".venv\Scripts\python.exe" -X utf8 "src\spustit.py"
