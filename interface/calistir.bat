@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === Adversarial Saldiri Arayuzu ===
where py >nul 2>nul
if errorlevel 1 (
  echo Python install manager bulunamadi. Once python.org dan kurun.
  pause
  exit /b
)
echo [0/3] Python 3.13 hazirlaniyor...
py install 3.13 --yes 2>nul || py install 3.13
set PY=py -V:3.13
%PY% --version || (echo Python 3.13 calismadi & pause & exit /b)
if not exist .venv (
  echo Sanal ortam olusturuluyor...
  %PY% -m venv .venv
)
echo [1/3] Kutuphaneler kuruluyor (ilk seferde 5-10 dakika surebilir)...
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
echo.
if not exist ornekler_tam\TAMAM.txt (
  echo [2/3] Imagenette deney resimleri indiriliyor - bir kez, ~1.5 GB...
  .venv\Scripts\python veri_hazirla.py tam
)
echo [3/3] Arayuz baslatiliyor. Tarayici kendiliginden acilacak: http://127.0.0.1:7860
.venv\Scripts\python app.py
pause
