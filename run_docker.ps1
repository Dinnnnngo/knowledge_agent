# Use the existing V3 volume. Only pass the selected key to Compose, never the full V2 file.
param([switch]$Build, [switch]$RefreshKey)
$ErrorActionPreference = 'Stop'
$previous = $env:KA_QWEN_SECRET
Push-Location $PSScriptRoot
try {
    $key = ([string]$env:DASHSCOPE_API_KEY).Trim()
    if (!$key) {
        $config = Join-Path (Split-Path $PSScriptRoot) 'knowledge_agent_v2\.env'
        if (Test-Path -LiteralPath $config -PathType Leaf) {
            $entry = Select-String -LiteralPath $config -Encoding UTF8 -CaseSensitive -Pattern '^\s*DASHSCOPE_API_KEY\s*=' | Select-Object -First 1
            if ($entry) {
                $key = ($entry.Line -split '=', 2)[1].Trim().Trim([char]34, [char]39).Trim()
            }
        }
    }
    if (!$key -or $key -match '[^!-~]') {
        throw 'No usable DASHSCOPE_API_KEY. Set it in this process or check the V2 configuration.'
    }
    $env:KA_QWEN_SECRET = "DASHSCOPE_API_KEY=$key"
    $options = @('compose', '-p', 'knowledge_agent_v3', '-f', 'compose.yaml', '-f', 'compose.qwen.yaml', 'up', '-d', '--wait')
    if ($Build) { $options += '--build' }
    if ($RefreshKey) { $options += '--force-recreate' }
    docker @options
    if ($LASTEXITCODE) { throw 'Docker Compose failed. Check Docker Desktop and port 8503.' }
    docker compose -p knowledge_agent_v3 exec -T knowledge python -c "import httpx; r=httpx.get('http://127.0.0.1:8765/api/health',headers={'X-KA-Client':'workspace'},trust_env=False); assert r.raise_for_status().json()['models'][0]=='qwen4'"
    if ($LASTEXITCODE) { throw 'Qwen4 is not available. Check the key and run again with -RefreshKey.' }
    Write-Host 'Qwen4 selected by default. Open http://127.0.0.1:8503'
}
finally {
    $env:KA_QWEN_SECRET = $previous
    $entry = $null
    $key = $null
    Pop-Location
}
