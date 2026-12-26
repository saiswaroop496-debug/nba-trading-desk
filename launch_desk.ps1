$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$env:PYTHONPATH = "$Root;$Root\src"

Write-Host "Starting NBA Quant & Exchange Trading Desk at http://127.0.0.1:8765 ..." -ForegroundColor Cyan
Start-Process "http://127.0.0.1:8765"
& "$Root\.venv\Scripts\python.exe" -m nba_pred.cli serve --host 127.0.0.1 --port 8765
