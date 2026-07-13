$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = "src"
$log = Join-Path "output" "refill_9s_log.txt"
"=== refill 9s started $(Get-Date -Format o) ===" | Out-File -FilePath $log -Encoding utf8
python -u scripts/run_batch.py --refill-all --limit 5000 2>&1 | Tee-Object -FilePath $log -Append
"=== refill 9s finished $(Get-Date -Format o) exit=$LASTEXITCODE ===" | Out-File -FilePath $log -Append -Encoding utf8
exit $LASTEXITCODE
