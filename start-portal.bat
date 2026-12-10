@echo off
rem Start the autoclip portal (Windows). First run installs the packages.
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
where ffmpeg >nul 2>nul || (echo ffmpeg tidak ditemukan. Pasang ffmpeg dan tambahkan folder bin-nya ke PATH. & goto fail)
where python >nul 2>nul || (echo Python tidak ditemukan. Pasang dari python.org dan centang "Add python.exe to PATH". & goto fail)
if not exist .venv\installed.ok (
  echo Menyiapkan pertama kali, ini butuh beberapa menit...
  if not exist .venv\Scripts\python.exe python -m venv .venv || goto fail
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt || goto fail
  echo ok> .venv\installed.ok
)
.venv\Scripts\python -m portal %*
exit /b 0
:fail
echo.
echo Gagal. Lihat pesan di atas.
pause
exit /b 1
