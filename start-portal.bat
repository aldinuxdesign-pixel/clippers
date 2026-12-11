@echo off
rem Start the autoclip portal (Windows). First run installs the packages.
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
where python >nul 2>nul || (echo Python tidak ditemukan. Pasang dari python.org dan centang "Add python.exe to PATH". & goto fail)
rem ffmpeg with libass (captions): the same conda-forge build as on Mac/Linux, in .ffmpeg\env
if not exist .ffmpeg\env\Library\bin\ffmpeg.exe (
  echo Memasang ffmpeg 9.1 dari conda-forge ke .ffmpeg\env, sekitar 300 MB...
  if not exist .ffmpeg\tools mkdir .ffmpeg\tools
  if not exist .ffmpeg\tools\micromamba.exe curl -fsSL -o .ffmpeg\tools\micromamba.exe https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-win-64.exe || goto fail
  set "MAMBA_ROOT_PREFIX=%CD%\.ffmpeg\mamba"
  .ffmpeg\tools\micromamba.exe create -y -q -p "%CD%\.ffmpeg\env" -c conda-forge "ffmpeg=9.1.0=gpl*" || goto fail
)
rem packages: installed again whenever a requirements file changes (after a git pull)
copy /b requirements.txt+requirements-voice.txt+requirements-music.txt .venv_reqs.tmp >nul 2>nul
for /f "skip=1 delims=" %%h in ('certutil -hashfile .venv_reqs.tmp SHA1') do if not defined STAMP2 set "STAMP2=%%h"
del .venv_reqs.tmp >nul 2>nul
set /p OLDSTAMP=<.venv\installed.ok 2>nul
if not "%OLDSTAMP%"=="%STAMP2%" (
  echo Menyiapkan paket, ini butuh beberapa menit...
  if not exist .venv\Scripts\python.exe python -m venv .venv || goto fail
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt -r requirements-voice.txt -r requirements-music.txt || goto fail
  >.venv\installed.ok echo %STAMP2%
)
.venv\Scripts\python -m portal %*
exit /b 0
:fail
echo.
echo Gagal. Lihat pesan di atas.
pause
exit /b 1
