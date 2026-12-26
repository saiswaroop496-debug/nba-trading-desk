# Daily OddsPapi pre-tip snapshot + catalog refresh wrapper (reads ODDSPAPI_API_KEY from env or .env)
$ErrorActionPreference = "Stop"
$RepoRoot = "C:\Users\sai\.gemini\antigravity\scratch\nba-prediction-model"
Set-Location $RepoRoot
$env:PYTHONPATH = "$RepoRoot;$RepoRoot\src"

# Load ODDSPAPI_API_KEY from gitignored .env if not already in environment
$EnvFile = Join-Path $RepoRoot ".env"
if (-not $env:ODDSPAPI_API_KEY -and (Test-Path $EnvFile)) {
    Get-Content $EnvFile | ForEach-Object {
        if ($_ -match "^ODDSPAPI_API_KEY=(.+)$") {
            $env:ODDSPAPI_API_KEY = $Matches[1].Trim().Trim('"')
        }
    }
}

if (-not $env:ODDSPAPI_API_KEY) {
    Write-Error "ODDSPAPI_API_KEY not set in environment or .env"
    exit 1
}

.\.venv\Scripts\python.exe -m collectors.catalog --seasons 2027 --refresh
.\.venv\Scripts\python.exe -m collectors.oddspapi --days-ahead 2 --bookmakers 1xbet,pinnacle --max-fixtures 20
.\.venv\Scripts\python.exe -m nba_pred.cli monitor
