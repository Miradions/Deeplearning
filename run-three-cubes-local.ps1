param(
    [string]$RunDir,
    [string]$OutputDir,
    [ValidateSet(0, 1, 2)]
    [int]$Seed = 1,
    [switch]$AllSeeds
)

# CPU inference is sufficient for the small policy; MuJoCo simulation is CPU work.
# No dependency installation, VSC access, training or checkpoint modification.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $pythonPath = Join-Path $PSScriptRoot '.venv-aloha\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $pythonPath)) {
        throw 'Missing .venv-aloha\Scripts\python.exe.'
    }
    $preflightArgs = @('project-files/scripts/evaluate_three_cubes.py', '--preflight')
    if ($AllSeeds) { $preflightArgs += '--all-seeds' }
    else { $preflightArgs += @('--seed', $Seed) }
    if ($RunDir) { $preflightArgs += @('--run-dir', $RunDir) }
    & $pythonPath @preflightArgs
    if ($LASTEXITCODE -ne 0) {
        throw 'Trained checkpoint preflight failed. Supply the original final_model.zip, vecnormalize.pkl and config.yaml in -RunDir. Smoke models cannot replace these artifacts.'
    }
    foreach ($testPattern in @('test_three_cube_diagnostic.py', 'test_inference.py')) {
        & $pythonPath -m unittest discover -s project-files/tests -p $testPattern -v
        if ($LASTEXITCODE -ne 0) { throw "Regression failed: $testPattern" }
    }
    if (-not $OutputDir) {
        $stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
        $OutputDir = "results/three-cube-policy-local-$stamp"
    }
    $evaluationArgs = @('project-files/scripts/evaluate_three_cubes.py',
                        '--actor', 'policy', '--output-dir', $OutputDir)
    if ($AllSeeds) { $evaluationArgs += '--all-seeds' }
    else { $evaluationArgs += @('--seed', $Seed) }
    if ($RunDir) { $evaluationArgs += @('--run-dir', $RunDir) }
    & $pythonPath @evaluationArgs
    if ($LASTEXITCODE -ne 0) { throw 'Three-cube evaluation failed; preserve any partial results.' }
    Write-Output "THREE_CUBE_LOCAL=PASS archive=$OutputDir"
} finally {
    Pop-Location
}
