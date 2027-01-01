param(
  [string]$Python = ""
)

$ErrorActionPreference = "Stop"

if (-not $Python) {
  $candidates = @(
    (Join-Path $PSScriptRoot ".venv\Scripts\python.exe"),
    (Join-Path $PSScriptRoot "venv\Scripts\python.exe"),
    (Join-Path $PSScriptRoot "..\karaose-editor\scripts\judgement-extractor\.venv\Scripts\python.exe"),
    "python"
  )

  foreach ($candidate in $candidates) {
    if ($candidate -eq "python" -or (Test-Path $candidate)) {
      $Python = $candidate
      break
    }
  }
}

Write-Host "Building judgement-extractor.exe using: $Python"

& $Python -m PyInstaller `
  --noconfirm `
  --clean `
  --onefile `
  --name "judgement-extractor" `
  --paths "src" `
  --collect-data "basic_pitch" `
  --collect-submodules "judgement_extractor" `
  --collect-submodules "onnxruntime" `
  --collect-binaries "onnxruntime" `
  --collect-all "soundfile" `
  --hidden-import "pretty_midi" `
  "extract.py"

if ($LASTEXITCODE -ne 0) {
  throw "PyInstaller failed with exit code $LASTEXITCODE"
}

Write-Host "Built: $(Join-Path $PSScriptRoot 'dist\judgement-extractor.exe')"
