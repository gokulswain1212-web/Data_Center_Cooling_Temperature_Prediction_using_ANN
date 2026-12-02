param(
    [string]$HostAddress = "127.0.0.1",
    [int]$Port = 8080,
    [int]$StreamlitPort = 8501
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

Set-Location $projectRoot
$env:DATA_CENTER_HOST = $HostAddress
$env:DATA_CENTER_PORT = "$Port"

Write-Host "Starting dashboard API at http://${HostAddress}:${Port}"
Start-Process -FilePath "python" -ArgumentList "backend/static_server.py" -WorkingDirectory $projectRoot

Write-Host "Starting Streamlit dashboard at http://${HostAddress}:${StreamlitPort}"
Start-Process -FilePath "python" -ArgumentList "-m", "streamlit", "run", "frontend/app.py", "--server.headless", "true", "--server.address", $HostAddress, "--server.port", "$StreamlitPort" -WorkingDirectory $projectRoot
