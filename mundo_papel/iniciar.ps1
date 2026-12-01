$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$projectPython = Join-Path $PSScriptRoot '../.venv/Scripts/python.exe'
$localPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (Test-Path -LiteralPath $projectPython) {
    $appPython = $projectPython
} elseif (Test-Path -LiteralPath $localPython) {
    $appPython = $localPython
} else {
    Write-Host 'Preparando el entorno de Entre Pliegues...'
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.11 -m venv .venv
    } else {
        & python -m venv .venv
    }
    if ($LASTEXITCODE -ne 0) { throw 'Instala Python 3.11 de 64 bits y vuelve a ejecutar Iniciar.cmd.' }
    $appPython = $localPython
}
& $appPython -c "import importlib.util,sys; sys.exit(0 if all(importlib.util.find_spec(m) is not None for m in ('pygame','OpenGL','numpy','PIL','manifold3d')) else 1)"
if ($LASTEXITCODE -ne 0) {
    & $appPython -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'No se pudieron instalar las dependencias. Comprueba la conexión a Internet.' }
}
& $appPython main.py
exit $LASTEXITCODE
