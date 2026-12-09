@echo off
rem Double-click launcher for Windows: runs run_web_ui.ps1, which sits next to this file, and
rem keeps the window open at the end so that its messages can be read.
rem
rem Windows does not run .ps1 files on a double click (it opens them in an editor), and by
rem default it refuses to run script files at all. This file gets round both: it can be
rem double-clicked in Explorer, and "-ExecutionPolicy Bypass" applies to this one run only,
rem without changing any setting. Options are passed on, for example:
rem
rem   scripts\run_web_ui.cmd --check
rem
rem Everything the launcher does is in run_web_ui.ps1. Keep this file in plain ASCII with
rem Windows line endings (CRLF).
rem First of all, go to the root of the project (the folder above this file). run_web_ui.ps1
rem does the same; doing it here too means nothing depends on where the window was opened.
cd /d "%~dp0.."
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_web_ui.ps1" %*
set "run_web_ui_code=%errorlevel%"
echo.
pause
exit /b %run_web_ui_code%

