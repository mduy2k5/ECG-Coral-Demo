param([int]$Port = 8502)
$ErrorActionPreference = 'Stop'
$demoPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $demoPython)) {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        & uv venv --python 3.12 (Join-Path $PSScriptRoot '.venv')
        if ($LASTEXITCODE -ne 0) { throw 'Không tạo được môi trường Python.' }
        & uv pip install --python $demoPython -r (Join-Path $PSScriptRoot 'requirements.txt')
        if ($LASTEXITCODE -ne 0) { throw 'Không cài được thư viện.' }
    } else {
        throw 'Chưa có môi trường .venv. Xem README.md để cài Python và thư viện.'
    }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    & $demoPython -m streamlit run (Join-Path $PSScriptRoot 'app.py') --global.developmentMode false --server.port $Port --server.address 127.0.0.1
} finally {
    Pop-Location
}
