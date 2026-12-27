param([string]$Root='E:\MSAN_Research_Development')
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
 python -m unittest test_optimization
 if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
 python MSAN_6G_6F_4.py $Root
 if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
} finally { Pop-Location }
