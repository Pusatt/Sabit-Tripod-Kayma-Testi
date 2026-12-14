# Runs the whole M7 lab pipeline in order and writes one log per step to results\logs.
# Usage (from the project root):  powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$logs = Join-Path $root "results\logs"
New-Item -ItemType Directory -Force $logs | Out-Null

$steps = @(
    @("tests", "-m", "pytest", "-q"),
    @("synth", "-m", "m7lab.cli", "synth"),
    @("hotpix_raw", "-m", "m7lab.cli", "hotpix", "--source", "raw"),
    @("detect_raw", "-m", "m7lab.cli", "detect", "--source", "raw"),
    @("analyze_raw", "-m", "m7lab.cli", "analyze", "--source", "raw"),
    @("solve_raw", "-m", "m7lab.cli", "solve", "--source", "raw"),
    @("hotpix_jpg", "-m", "m7lab.cli", "hotpix", "--source", "jpg"),
    @("detect_jpg", "-m", "m7lab.cli", "detect", "--source", "jpg"),
    @("analyze_jpg", "-m", "m7lab.cli", "analyze", "--source", "jpg"),
    @("solve_jpg", "-m", "m7lab.cli", "solve", "--source", "jpg"),
    @("report", "-m", "m7lab.cli", "report")
)
foreach ($s in $steps) {
    $name = $s[0]
    $args = $s[1..($s.Length - 1)]
    Write-Host "== $name"
    $log = Join-Path $logs "$name.log"
    & $py @args *> $log
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $name (see $log)"; exit 1 }
    Get-Content $log -Tail 3
}
Write-Host "all steps finished"
