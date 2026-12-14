# Use the local Codex Python and the project-only packages when available.
$ErrorActionPreference = 'Stop'
$python = Join-Path $HOME '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
$localDeps = Join-Path $PSScriptRoot 'tmp/deps'
if (-not (Test-Path -LiteralPath $localDeps)) {
    $localDeps = Join-Path $PSScriptRoot '../../MT-connectivity/tmp/deps'
}
$previousPath = $env:PYTHONPATH
try {
    if ((Test-Path -LiteralPath $localDeps) -and (Test-Path -LiteralPath $python)) {
        $env:PYTHONPATH = $localDeps
    } else {
        $python = (Get-Command python -ErrorAction Stop).Source
    }
    & $python -B (Join-Path $PSScriptRoot 'reproduce.py') verify
    if ($LASTEXITCODE -ne 0) { throw 'Verification failed. See README.md for package requirements.' }
} finally {
    $env:PYTHONPATH = $previousPath
}
