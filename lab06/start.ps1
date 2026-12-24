param(
    [string]$Python,
    [string]$StateDir,
    [switch]$Cpu
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (!$Python) { $Python = Join-Path $root '.runtime\lab06-venv\Scripts\python.exe' }
if (!$StateDir) { $StateDir = Join-Path $root '.runtime\lab06' }
$StateDir = [IO.Path]::GetFullPath($StateDir)
$Python = (Resolve-Path -LiteralPath $Python).Path
$llama = Join-Path $root '.runtime\llama.cpp\llama-server.exe'
$chat = Join-Path $root '.runtime\models\qwen2.5-3b-instruct-q4_k_m.gguf'
$embedding = Join-Path $root '.runtime\models\Qwen3-Embedding-0.6B-Q8_0.gguf'
$gpuLayers = if ($Cpu) { '0' } else { '99' }
$env:PYTHONPATH = $root
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:NO_PROXY = '127.0.0.1,localhost'
$env:LANGFLOW_CONFIG_DIR = Join-Path $StateDir 'langflow'
$env:TON_PROFILE_PATH = Join-Path $StateDir 'profiles.json'
$env:LANGFLOW_SAVE_DB_IN_CONFIG_DIR = 'true'
$env:LANGFLOW_AUTO_LOGIN = 'true'
$env:LANGFLOW_SKIP_AUTH_AUTO_LOGIN = 'true'
$env:LANGFLOW_SSRF_ALLOWED_HOSTS = '127.0.0.1'
$env:LANGFLOW_PROVIDER_CREDENTIAL_ALLOWED_HOSTS = 'http://127.0.0.1'
$env:LANGFLOW_DO_NOT_TRACK = 'true'
$env:ANONYMIZED_TELEMETRY = 'false'
$env:LANGFLOW_VARIABLES_TO_GET_FROM_ENVIRONMENT = 'OPENAI_COMPATIBLE_BASE_URL,OPENAI_COMPATIBLE_API_KEY'
$env:OPENAI_COMPATIBLE_BASE_URL = 'http://127.0.0.1:8080/v1'
$env:OPENAI_COMPATIBLE_API_KEY = 'local'
$env:TON_LLM_BASE_URL = $env:OPENAI_COMPATIBLE_BASE_URL
$env:TON_LLM_MODEL = 'qwen2.5-3b'
$env:TON_EMBED_BASE_URL = 'http://127.0.0.1:8083/v1'
$env:TON_EMBED_MODEL = 'qwen3-embed'
$env:TON_MCP_PORT = '8090'

New-Item -ItemType Directory -Path $StateDir -Force | Out-Null
$processes = @()

function Start-ServiceProcess($name, $exe, $arguments, $directory) {
    Start-Process -FilePath $exe -ArgumentList $arguments -WorkingDirectory $directory -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $StateDir "$name.out.log") -RedirectStandardError (Join-Path $StateDir "$name.err.log")
}

try {
    $llamaDir = Split-Path -Parent $llama
    $processes += Start-ServiceProcess 'chat' $llama @(
        '-m', ('"' + $chat + '"'), '--alias', 'qwen2.5-3b', '--host', '127.0.0.1',
        '--port', '8080', '-ngl', $gpuLayers, '-c', '4096', '-np', '1'
    ) $llamaDir
    $processes += Start-ServiceProcess 'embeddings' $llama @(
        '-m', ('"' + $embedding + '"'), '--alias', 'qwen3-embed', '--embeddings', '--pooling', 'last',
        '--host', '127.0.0.1', '--port', '8083', '-ngl', $gpuLayers, '-c', '4096',
        '-b', '1024', '-ub', '1024', '-np', '1'
    ) $llamaDir
    $processes += Start-ServiceProcess 'mcp' $Python @('-X', 'utf8', '-m', 'lab06.mcp_server') $root
    $processes += Start-ServiceProcess 'langflow' $Python @(
        '-X', 'utf8', '-m', 'langflow', 'run', '--host', '127.0.0.1', '--port', '7860', '--no-open-browser'
    ) $root
    Write-Host 'Langflow: http://127.0.0.1:7860'
    Write-Host "Logs: $StateDir"
    while ($true) {
        $finished = $processes | Where-Object HasExited | Select-Object -First 1
        if ($finished) { throw "A service stopped (PID $($finished.Id)). See logs in $StateDir." }
        Start-Sleep -Seconds 1
    }
}
finally {
    foreach ($process in $processes) {
        if (!$process.HasExited) { Stop-Process -Id $process.Id }
    }
}
