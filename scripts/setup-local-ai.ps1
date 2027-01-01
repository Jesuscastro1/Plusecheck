$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
function Invoke-CheckedCommand {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed ($LASTEXITCODE)" }
}
Invoke-CheckedCommand uv @('sync','--locked','--all-packages','--extra','cu128')
Invoke-CheckedCommand nvidia-smi @('--query-gpu=name,memory.free','--format=csv')
Invoke-CheckedCommand ollama @('pull','qwen3.5:4b')
Invoke-CheckedCommand ollama @('create','pulsecheck-ai','-f','local_ai/Modelfile')
Invoke-CheckedCommand ollama @('pull','qwen3:4b')
Invoke-CheckedCommand uv @('run','python','-m','local_ai','benchmark')
