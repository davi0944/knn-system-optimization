param([switch]$Quick, [string]$Out = ('runs/' + (Get-Date -Format 'yyyyMMdd_HHmmss')))
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
python verify.py
if ($LASTEXITCODE -ne 0) { throw 'Verification failed' }
if ($Quick) { python benchmark.py --quick --out $Out } else { python benchmark.py --out $Out }
if ($LASTEXITCODE -ne 0) { throw 'Benchmark failed' }
python report.py --results $Out
if ($LASTEXITCODE -ne 0) { throw 'Report failed' }
Write-Host "Completed: $Out"
