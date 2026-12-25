$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

if ($env:CURL_CA_BUNDLE -and -not (Test-Path -LiteralPath $env:CURL_CA_BUNDLE)) {
    Write-Warning 'CURL_CA_BUNDLE pokazuje na nepostojeću datoteku; uklanja se samo za ovu sesiju.'
    Remove-Item Env:CURL_CA_BUNDLE
}

if (Test-Path '.\.venv\Scripts\python.exe') {
    $python = '.\.venv\Scripts\python.exe'
} else {
    $python = 'py'
}

Write-Host 'Pokretanje Qdranta...'
docker compose up -d qdrant
if ($LASTEXITCODE -ne 0) {
    throw 'Qdrant nije pokrenut. Pokrenite Docker Desktop i pokušajte ponovo.'
}

$spreman = $false
for ($pokusaj = 0; $pokusaj -lt 60; $pokusaj++) {
    try {
        $odgovor = Invoke-WebRequest -Uri 'http://localhost:6333/readyz' -UseBasicParsing -TimeoutSec 2
        if ($odgovor.StatusCode -eq 200) { $spreman = $true; break }
    } catch {
        Start-Sleep -Seconds 2
    }
}
if (-not $spreman) {
    throw 'Qdrant nije spreman. Provjerite Docker Desktop i port 6333.'
}

Write-Host 'Provjera kesa i demo kolekcija...'
& $python -m clonebench index
if ($LASTEXITCODE -ne 0) { throw 'Indeksiranje nije uspjelo; pogledajte poruku iznad.' }
Write-Host 'Pokretanje GUI-ja...'
& $python -m clonebench gui
if ($LASTEXITCODE -ne 0) { throw 'GUI nije pokrenut; pogledajte poruku iznad.' }
