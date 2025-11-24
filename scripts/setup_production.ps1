# RefundGuard Production Setup Script
# This script automates the production deployment setup for RefundGuard

Write-Host "=== RefundGuard Production Setup ===" -ForegroundColor Cyan
Write-Host ""

# Stop on errors
$ErrorActionPreference = "Stop"

# 1. Check Python version
Write-Host "[1/7] Checking Python version..." -ForegroundColor Yellow
$pythonVersion = python --version 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Python is not installed or not in PATH" -ForegroundColor Red
    exit 1
}
Write-Host "Found: $pythonVersion" -ForegroundColor Green

# 2. Check if virtual environment exists
Write-Host "[2/7] Checking virtual environment..." -ForegroundColor Yellow
if (!(Test-Path "venv")) {
    Write-Host "Virtual environment not found. Creating..." -ForegroundColor Yellow
    python -m venv venv
    Write-Host "Virtual environment created" -ForegroundColor Green
} else {
    Write-Host "Virtual environment already exists" -ForegroundColor Green
}

# 3. Activate virtual environment and install dependencies
Write-Host "[3/7] Installing dependencies..." -ForegroundColor Yellow
& .\venv\Scripts\Activate.ps1
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Failed to install dependencies" -ForegroundColor Red
    exit 1
}
Write-Host "Dependencies installed successfully" -ForegroundColor Green

# 4. Check if ML model exists
Write-Host "[4/7] Checking ML model..." -ForegroundColor Yellow
if (!(Test-Path "models/risk_model.pkl")) {
    Write-Host "ML model not found. Training..." -ForegroundColor Yellow
    python scripts/train_fraud_model.py
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: Failed to train ML model" -ForegroundColor Red
        exit 1
    }
    Write-Host "ML model trained successfully" -ForegroundColor Green
} else {
    Write-Host "ML model already exists" -ForegroundColor Green
}

# 5. Validate environment variables (Optional)
Write-Host "[5/7] Checking environment variables..." -ForegroundColor Yellow
$envVars = @{
    "REFUNDGUARD_API_URL" = "http://127.0.0.1:8000"
    "REFUNDGUARD_API_KEY" = "dev-demo-key"
}

foreach ($var in $envVars.Keys) {
    if ([string]::IsNullOrEmpty($env:$var)) {
        Write-Host "  - $var not set, using default: $($envVars[$var])" -ForegroundColor Gray
    } else {
        Write-Host "  - $var is configured" -ForegroundColor Green
    }
}

# 6. Kill any existing server processes
Write-Host "[6/7] Checking for existing server processes..." -ForegroundColor Yellow
$serverProc = Get-Process | Where-Object { $_.CommandLine -like "*refund_guard_mcp_server.py*" } 2>$null
if ($serverProc) {
    Write-Host "Found running server process. Stopping..." -ForegroundColor Yellow
    Stop-Process -Id $serverProc.Id -Force
    Start-Sleep -Seconds 2
    Write-Host "Server stopped" -ForegroundColor Green
} else {
    Write-Host "No existing server process found" -ForegroundColor Green
}

# 7. Start services
Write-Host "[7/7] Starting services..." -ForegroundColor Yellow
Write-Host ""
Write-Host "Starting MCP Server..." -ForegroundColor Cyan
Start-Process -FilePath "python" -ArgumentList "refund_guard_mcp_server.py" -WindowStyle Normal -PassThru | Out-Null
Start-Sleep -Seconds 3

Write-Host "Starting Gradio UI..." -ForegroundColor Cyan
Start-Process -FilePath "python" -ArgumentList "gradio_app.py" -WindowStyle Normal -PassThru | Out-Null
Start-Sleep -Seconds 3

Write-Host ""
Write-Host "=== Setup Complete ===" -ForegroundColor Green
Write-Host ""
Write-Host "Services Started:" -ForegroundColor Cyan
Write-Host "  - MCP Server: http://127.0.0.1:8000" -ForegroundColor White
Write-Host "  - Gradio UI: http://127.0.0.1:7860" -ForegroundColor White
Write-Host ""
Write-Host "To stop services, use: Get-Process python | Stop-Process" -ForegroundColor Gray
Write-Host ""
