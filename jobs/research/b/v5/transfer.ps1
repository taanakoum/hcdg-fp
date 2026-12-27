# Laptop side of the campaign (PowerShell). Set these two first; nothing personal is stored in this file:
#   $env:RUCHE = "<login>@ruche.mesocentre.universite-paris-saclay.fr"      $env:RUCHE_STATE = "/workdir/<login>/p14-b/state"
# .\jobs\research\b\v5\transfer.ps1 code  <folder for the bundles>              the branch and the submodule to Ruche, without a server in between
# .\jobs\research\b\v5\transfer.ps1 send  <folder with p14-b-data.tar>        archive of the data to Ruche, with its digest
# .\jobs\research\b\v5\transfer.ps1 fetch <new folder>                        results back, unpacked and compared
param([Parameter(Mandatory)][ValidateSet("code", "send", "fetch")][string]$What, [Parameter(Mandatory)][string]$Folder, [string]$Campaign = "b-v5")
$ErrorActionPreference = "Stop"
if (-not $env:RUCHE -or -not $env:RUCHE_STATE) { throw "set RUCHE and RUCHE_STATE first (see the top of this file)" }
if ($What -eq "code") {
    if (git status --porcelain) { throw "commit first: a bundle holds commits and nothing else" }
    New-Item -ItemType Directory -Force $Folder | Out-Null
    $at = (Resolve-Path $Folder).Path
    git bundle create "$at\p14-b-code.bundle" step-21-b-v5
    if ($LASTEXITCODE) { throw "the branch could not be packed" }
    git -C external/HMM-model bundle create "$at\p14-b-submodule.bundle" HEAD
    if ($LASTEXITCODE) { throw "the submodule could not be packed" }
    ssh $env:RUCHE "mkdir -p '$env:RUCHE_STATE'"
    if ($LASTEXITCODE) { throw "ssh failed" }
    scp "$at\p14-b-code.bundle" "$at\p14-b-submodule.bundle" "$($env:RUCHE):$env:RUCHE_STATE/"
    if ($LASTEXITCODE) { throw "scp failed" }
    "sent: $(git rev-parse --short step-21-b-v5)"
} elseif ($What -eq "send") {
    $tar = Join-Path $Folder "p14-b-data.tar"
    $sum = (Get-FileHash $tar -Algorithm SHA256).Hash.ToLower()
    [IO.File]::WriteAllText("$tar.sha256", "$sum  p14-b-data.tar`n")
    ssh $env:RUCHE "mkdir -p '$env:RUCHE_STATE'"
    if ($LASTEXITCODE) { throw "ssh failed" }
    scp $tar "$tar.sha256" "$($env:RUCHE):$env:RUCHE_STATE/"
    if ($LASTEXITCODE) { throw "scp failed" }
    ssh $env:RUCHE "cd '$env:RUCHE_STATE' && sha256sum -c p14-b-data.tar.sha256 && tar --skip-old-files -xf p14-b-data.tar"
    if ($LASTEXITCODE) { throw "the archive did not arrive as it was sent" }
    "data are in place"
} else {
    if (Test-Path $Folder) { throw "$Folder exists: results are never unpacked over others" }
    $here = New-Item -ItemType Directory "$Folder-download"
    scp "$($env:RUCHE):$env:RUCHE_STATE/results/$Campaign-results.*" $here
    if ($LASTEXITCODE) { throw "scp failed" }
    python -B -m scripts.research.b.collect_results --check (Join-Path $here "$Campaign-results.tar.gz") --into $Folder
    if ($LASTEXITCODE) { throw "the results differ from what was packed" }
}
