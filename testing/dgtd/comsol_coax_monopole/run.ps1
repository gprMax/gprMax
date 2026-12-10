param(
    [Parameter(Mandatory=$true)][string]$RunDir,
    [string]$ComsolRoot="C:/Program Files/COMSOL/COMSOL64/Multiphysics"
)
$ErrorActionPreference="Stop"
$dir=(New-Item -Force -ItemType Directory $RunDir).FullName
if (Test-Path "$dir/monopole_cut.csv") {throw 'Use a fresh directory for this simulation'}
& "$ComsolRoot/java/win64/jre/bin/javac.exe" -proc:none -cp "$ComsolRoot/plugins/*" -d $dir "$PSScriptRoot/CoaxMonopole.java"
if ($LASTEXITCODE) {exit $LASTEXITCODE}
Push-Location $dir
try {
    & "$ComsolRoot/bin/win64/comsolbatch.exe" -np 4 -prefsdir "$dir/prefs" -tmpdir "$dir/tmp" -configuration "$dir/config" -inputfile "$dir/CoaxMonopole.class" -outputfile "$dir/monopole.mph" -batchlog "$dir/fem.log"
    if ($LASTEXITCODE -or !(Test-Path "$dir/monopole_cut.csv")) {throw 'Missing COMSOL result export; inspect fem.log'}
} finally {Pop-Location}
