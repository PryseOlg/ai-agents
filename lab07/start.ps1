param([switch]$Cpu)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$state = Join-Path $root '.runtime\lab07'
$phoenix = (Resolve-Path -LiteralPath (Join-Path $root '.runtime\lab07-venv\Scripts\phoenix.exe')).Path
$env:PYTHONUTF8 = '1'
$env:PHOENIX_HOST = '127.0.0.1'
$env:PHOENIX_PORT = '6006'
$env:PHOENIX_WORKING_DIR = Join-Path $state 'phoenix'
$env:PHOENIX_TELEMETRY_ENABLED = 'false'
$env:PHOENIX_COLLECTOR_ENDPOINT = 'http://127.0.0.1:6006'
$env:ARIZE_PHOENIX_BATCH = 'false'
$env:NO_PROXY = '127.0.0.1,localhost'

New-Item -ItemType Directory -Path $env:PHOENIX_WORKING_DIR -Force | Out-Null
$collector = Start-Process -FilePath $phoenix -ArgumentList 'serve' -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $state 'phoenix.out.log') -RedirectStandardError (Join-Path $state 'phoenix.err.log')
try {
    $ready = $false
    for ($attempt = 0; $attempt -lt 45; $attempt++) {
        if ($collector.HasExited) { throw "Phoenix stopped. See logs in $state." }
        try {
            $null = Invoke-WebRequest -Uri "$env:PHOENIX_COLLECTOR_ENDPOINT/healthz" -UseBasicParsing -TimeoutSec 2
            $ready = $true
            break
        } catch {
            Start-Sleep -Seconds 1
        }
    }
    if (!$ready) { throw "Phoenix did not become ready. See logs in $state." }
    Write-Host "Phoenix: $env:PHOENIX_COLLECTOR_ENDPOINT"
    & (Join-Path $root 'lab06\start.ps1') -StateDir (Join-Path $state 'assistant') -Cpu:$Cpu
}
finally {
    if (!$collector.HasExited) { Stop-Process -Id $collector.Id }
}
