param(
    [string]$Python = "python",
    [string]$Model = "liquid/lfm-3-1.7b:free",
    [switch]$PromptForKey,
    [switch]$Full,
    [ValidateRange(1, 60)]
    [int]$DelaySeconds = 4
)

$ErrorActionPreference = "Stop"
if (-not $Model.EndsWith(":free")) {
    throw "Для этого прогона укажи модель OpenRouter с суффиксом :free."
}

$previous = [Environment]::GetEnvironmentVariable("OPENROUTER_API_KEY", "Process")
$setForRun = $false
try {
    if ([string]::IsNullOrWhiteSpace($previous)) {
        if (-not $PromptForKey) {
            throw "OPENROUTER_API_KEY отсутствует. Подключи переменную или запусти с -PromptForKey."
        }
        $secret = Read-Host "Вставь ключ OpenRouter (ввод скрыт)" -AsSecureString
        try {
            if ($secret.Length -eq 0) {
                throw "Ключ не введён."
            }
            $env:OPENROUTER_API_KEY = [Net.NetworkCredential]::new("", $secret).Password
            $setForRun = $true
        } finally {
            $secret.Dispose()
        }
    }

    $stamp = Get-Date -Format "yyyyMMdd-HHmmss-fff"
    $log = Join-Path $PSScriptRoot "logs/openrouter-$stamp.log"
    $mode = if ($Full) { "--evaluate" } else { "--smoke" }
    $delay = if ($Full) { @("--request-delay", $DelaySeconds) } else { @() }
    & $Python -B -X utf8 (Join-Path $PSScriptRoot "agent.py") --provider openrouter --model $Model $mode $log @delay
    if ($LASTEXITCODE -ne 0) {
        $code = $LASTEXITCODE
        Write-Host "Лог: $log"
        exit $code
    }
} finally {
    if ($setForRun) {
        [Environment]::SetEnvironmentVariable("OPENROUTER_API_KEY", $previous, "Process")
    }
}
