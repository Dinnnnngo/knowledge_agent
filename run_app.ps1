# V3 启动命令。只在显式选择时向后端提供已有百炼配置文件的位置。
param(
    [string]$Python = "$PSScriptRoot\.venv\Scripts\python.exe",
    [switch]$UseV2Qwen,
    [int]$ApiPort = 8765,
    [int]$UiPort = 8503
)
$ErrorActionPreference = "Stop"
$old = $env:KA_QWEN_CONFIG
Push-Location $PSScriptRoot
try {
    if ($UseV2Qwen) {
        $file = Join-Path (Split-Path $PSScriptRoot) "knowledge_agent_v2\.env"
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "V2 configuration not found." }
        $env:KA_QWEN_CONFIG = $file
    }
    & $Python -B -X utf8 launch.py --api-port $ApiPort --ui-port $UiPort
    if ($LASTEXITCODE -ne 0) { throw "V3 exited with code $LASTEXITCODE" }
}
finally {
    $env:KA_QWEN_CONFIG = $old
    Pop-Location
}
