$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$target = Join-Path $repo "build\studio-runtime"
if (Test-Path $target) { throw "Use a clean build directory" }
$base = (& python -c "import sys; print(sys.base_prefix)").Trim()
if ($LASTEXITCODE -ne 0) { throw "Python base unavailable" }
New-Item -ItemType Directory -Force $target | Out-Null
# Copy a clean, CI-provisioned CPython installation, then install dependencies
# into its private site-packages. No dependency downloads on the user's PC.
Copy-Item (Join-Path $base "*") $target -Recurse -Force
$site = Join-Path $target "Lib\site-packages"
# Use the exact CI-tested installation, rather than resolving dependencies twice.
if (-not (Test-Path (Join-Path $site "PySide6"))) { throw "Build environment has not been provisioned" }
Copy-Item foresight (Join-Path $site "foresight") -Recurse
Copy-Item studio (Join-Path $site "studio") -Recurse
$runtime = Join-Path $target "python.exe"
& $runtime -I -c "import foresight, studio, numpy, pandas, sklearn, PySide6; from pathlib import Path; from foresight.identity import implementation; print(implementation()); assert Path(foresight.__file__).resolve().is_relative_to(Path(r'$target').resolve())"
if ($LASTEXITCODE -ne 0) { throw "Relocated runtime smoke failed" }
& $runtime -I -m pip freeze --path $site | Set-Content (Join-Path $target "dependency-inventory.txt")
$env:QT_QPA_PLATFORM = "offscreen"
$smoke = Join-Path $env:RUNNER_TEMP ("foresight-smoke-" + [guid]::NewGuid())
Push-Location $env:RUNNER_TEMP
try {
    & $runtime -m studio --smoke --workspace $smoke --smoke-screenshots (Join-Path $repo "build\ui-screenshots")
    if ($LASTEXITCODE -ne 0) { throw "Desktop runtime smoke failed" }
} finally { Pop-Location }
