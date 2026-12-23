$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
# Build on Windows, not from Linux. Python 3.12 recommended.
python -m pip install pyinstaller==6.16.0 Pillow==11.3.0 numpy==2.2.6
if ($LASTEXITCODE -ne 0) { throw 'Dependencies failed' }
python -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
python -m PyInstaller --clean --noconfirm --onefile --windowed --name Olimpo_Recovery --hidden-import PIL.Image --collect-submodules PIL app.py
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
$p = Start-Process -FilePath (Join-Path $PSScriptRoot 'dist\Olimpo_Recovery.exe') -ArgumentList '--self-test' -PassThru
if (-not $p.WaitForExit(60000)) { Stop-Process -Id $p.Id -Force; throw 'GUI smoke test timed out' }
if ($p.ExitCode -ne 0) { throw "GUI smoke test failed: $($p.ExitCode)" }
Get-FileHash dist\Olimpo_Recovery.exe -Algorithm SHA256
