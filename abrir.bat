@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Usa os certificados do Windows: antivirus como o Kaspersky trocam os do download.
set UV_SYSTEM_CERTS=1
where uv >nul 2>nul
if errorlevel 1 (
  echo Instale o uv primeiro: https://docs.astral.sh/uv/getting-started/installation/
  pause
  exit /b 1
)
echo Abrindo o Raio-X da música. Deixe esta janela aberta enquanto usa.
uv run --no-dev analisador
pause
