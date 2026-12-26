$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (Test-Path ".venv\Scripts\python.exe") {
    & .\.venv\Scripts\python.exe web_main.py @args
} elseif (Test-Path "venv\Scripts\python.exe") {
    & .\venv\Scripts\python.exe web_main.py @args
} else {
    python web_main.py @args
}
