# Launch Backend and Frontend in separate PowerShell windows
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root\backend'; python app.py"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root\frontend'; npm run dev"
Write-Host "Started Flask Backend (http://127.0.0.1:5000) and React Frontend (http://localhost:5173)" -ForegroundColor Cyan
