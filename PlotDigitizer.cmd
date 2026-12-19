@echo off
setlocal
cd /d "%~dp0"

rem Double-click launcher for the Plot Digitizer.
rem
rem Nothing needs to be installed. The digitizer's Python runs INSIDE THE
rem BROWSER (Pyodide/WebAssembly), so this machine only has to serve a folder
rem of files over HTTP, which Windows PowerShell can do on its own. A local
rem Python install is optional and is used only to rebuild the payload during
rem development.
rem
rem The server runs with no window: it opens the app in the browser and stops by
rem itself once that tab is closed, so there is nothing to close by hand and
rem nothing left running afterwards. This window closes immediately; the brief
rem flash of it is the one thing a .cmd cannot avoid (PlotDigitizer.exe has no
rem window at all).
rem
rem Works from any folder: every path is derived from %~dp0, this file's own
rem location. Move or copy the folder anywhere, including a network share or a
rem synced folder that lands under a different drive and path on each machine.

set "PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if not exist "%PS%" set "PS=powershell.exe"

rem -ExecutionPolicy Bypass applies to this one invocation only; it does not
rem change any machine or user policy. Without it a default Windows install
rem refuses to run an unsigned .ps1 from disk. `start` detaches the server into
rem its own hidden process so this console can close straight away; serve.ps1
rem reports anything fatal in a message box, since there is no window to print
rem it to.
start "Plot Digitizer" "%PS%" -NoProfile -ExecutionPolicy Bypass ^
    -WindowStyle Hidden -File "%~dp0tools\serve.ps1" %*

endlocal
