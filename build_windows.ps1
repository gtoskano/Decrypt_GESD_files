$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
# Local reproducible Windows x64 build script (Python 3.12 + MSVC x64 tools required).
python -m pip install --no-deps --only-binary=:all: -r requirements-build-windows.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependencies failed' }
python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency consistency check failed' }

# Compile native C++ x64 DLLs (requires MSVC Developer PowerShell / cl.exe on PATH)
New-Item -ItemType Directory -Force -Path native | Out-Null
cl /nologo /O2 /LD /MT /EHsc experimental\phase3\exact_eoi_dp.cpp /Fe:native\exact_eoi_dp.dll /Fo:native\exact_eoi_dp.obj
if ($LASTEXITCODE -ne 0) { throw 'exact_eoi_dp.dll build failed' }
cl /nologo /O2 /LD /MT /EHsc experimental\phase4\deflate_reverse_v4.cpp /Fe:native\deflate_reverse_v4.dll /Fo:native\deflate_reverse_v4.obj
if ($LASTEXITCODE -ne 0) { throw 'deflate_reverse_v4.dll build failed' }
Remove-Item -ErrorAction SilentlyContinue native\*.obj, native\*.exp, native\*.lib

$env:OLIMPO_EOI_LIB = Join-Path $PSScriptRoot 'native\exact_eoi_dp.dll'
$env:OLIMPO_DEFLATE_V4_LIB = Join-Path $PSScriptRoot 'native\deflate_reverse_v4.dll'

python -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw 'Core & integration tests failed' }
python -m unittest experimental.phase3.test_exact_eoi_dp experimental.phase3.test_phase3_research experimental.phase4.test_phase4 -v
if ($LASTEXITCODE -ne 0) { throw 'Phase 3 & 4 tests failed' }

python -m PyInstaller --clean --noconfirm --onedir --windowed --name Olimpo_Recovery `
  --add-binary "native\exact_eoi_dp.dll;native" `
  --add-binary "native\deflate_reverse_v4.dll;native" `
  --hidden-import PIL.Image `
  --hidden-import PIL.JpegImagePlugin `
  --hidden-import PIL.PngImagePlugin `
  --collect-submodules experimental.phase3 `
  --collect-submodules experimental.phase4 `
  --exclude-module PIL.ImageMath `
  --exclude-module PIL._imagingmath `
  app.py
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller build failed' }

python scripts/check_frozen_candidate.py dist\Olimpo_Recovery\Olimpo_Recovery.exe
if ($LASTEXITCODE -ne 0) { throw 'Frozen archive audit failed' }

$p = Start-Process -FilePath (Join-Path $PSScriptRoot 'dist\Olimpo_Recovery\Olimpo_Recovery.exe') -ArgumentList '--self-test' -PassThru
if (-not $p.WaitForExit(120000)) { Stop-Process -Id $p.Id -Force; throw 'Frozen GUI self-test timed out' }
if ($p.ExitCode -ne 0) { throw "Frozen GUI self-test failed: $($p.ExitCode)" }

Get-FileHash dist\Olimpo_Recovery\Olimpo_Recovery.exe -Algorithm SHA256
Get-FileHash dist\Olimpo_Recovery\_internal\native\exact_eoi_dp.dll -Algorithm SHA256
Get-FileHash dist\Olimpo_Recovery\_internal\native\deflate_reverse_v4.dll -Algorithm SHA256
