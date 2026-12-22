# Launch (or resume) the core grid on Windows, showing progress and appending it to runs\grid.log.
#   & .\scripts\run_grid.ps1
# Stop with Ctrl+C; run the same line again to resume (finished runs are skipped,
# an interrupted run continues from its last checkpoint).
Set-Location (Split-Path -Parent $PSScriptRoot)
New-Item -ItemType Directory -Force runs | Out-Null
$env:PYTHONUNBUFFERED = "1"
& .\.venv\Scripts\python.exe scripts\run_grid.py @args 2>&1 | ForEach-Object {
    $line = "$_"
    Write-Host $line
    Add-Content -Path runs\grid.log -Value $line -Encoding utf8
}
