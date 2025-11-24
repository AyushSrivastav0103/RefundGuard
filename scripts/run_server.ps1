# scripts/run_server.ps1  (robust .env loader + start)
if (Test-Path ".env") {
    Write-Host "Loading .env file..." -ForegroundColor Cyan
    Get-Content ".env" | ForEach-Object {
        if ($_ -match '^\s*([^#][^=]*)=(.*)$') {
            $key = $matches[1].Trim()
            $value = $matches[2].Trim()
            # strip surrounding quotes if present
            if ($value.StartsWith('"') -and $value.EndsWith('"')) {
                $value = $value.Substring(1, $value.Length - 2)
            } elseif ($value.StartsWith("'") -and $value.EndsWith("'")) {
                $value = $value.Substring(1, $value.Length - 2)
            }
            # final trim
            $key = $key.Trim()
            $value = $value.Trim()
            [Environment]::SetEnvironmentVariable($key, $value, "Process")

            # print a short preview safely
            $preview = if ($value.Length -gt 10) { $value.Substring(0,10) + "..." } else { $value }
            Write-Host ("Loaded: {0} = {1}" -f $key, $preview)
        }
    }
} else {
    Write-Host ".env not found" -ForegroundColor Yellow
}

# Activate venv if present
$VENV_DIR = "venv"
if (Test-Path "$VENV_DIR\Scripts\Activate.ps1") {
    Write-Host "Activating virtualenv at $VENV_DIR" -ForegroundColor Cyan
    & "$VENV_DIR\Scripts\Activate.ps1"
} elseif (Test-Path ".venv\Scripts\Activate.ps1") {
    Write-Host "Activating virtualenv at .venv" -ForegroundColor Cyan
    & ".venv\Scripts\Activate.ps1"
} else {
    Write-Host "No virtualenv found. Make sure you have activated your venv." -ForegroundColor Yellow
}

# start uvicorn
Write-Host "Starting RefundGuard MCP server (host 0.0.0.0:8000)" -ForegroundColor Green
uvicorn refund_guard_mcp_server:app --reload --host 0.0.0.0 --port 8000
