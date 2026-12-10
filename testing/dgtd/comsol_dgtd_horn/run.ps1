param([string]$RunDir, [string]$ComsolRoot="C:/Program Files/COMSOL/COMSOL64/Multiphysics", [switch]$ExportOnly, [switch]$Refined, [switch]$Notch)
$ErrorActionPreference="Stop"
New-Item -ItemType Directory -Force $RunDir | Out-Null
$dir=(Resolve-Path $RunDir).Path
& "$ComsolRoot/java/win64/jre/bin/javac.exe" -proc:none -cp "$ComsolRoot/plugins/*" -d $dir "$PSScriptRoot/HornFEM.java" "$PSScriptRoot/ExportHorn.java" "$PSScriptRoot/RefinedHorn.java" "$PSScriptRoot/NotchHorn.java"
if ($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
$name=if($ExportOnly){"ExportHorn"}elseif($Refined){"RefinedHorn"}elseif($Notch){"NotchHorn"}else{"HornFEM"}
$prefix=if($ExportOnly){"export"}else{"fem"}
Push-Location $dir
try {
    & "$ComsolRoot/bin/win64/comsolbatch.exe" -np 6 -prefsdir "$dir/prefs" -tmpdir "$dir/tmp" -configuration "$dir/config" -inputfile "$dir/$name.class" -outputfile "$dir/$prefix.mph" -batchlog "$dir/$prefix.log" *> "$dir/${prefix}_console.log"
} finally { Pop-Location }
if ($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
if($Notch) { & python "$PSScriptRoot/format_export.py" $dir --s11-only --frequencies 8.2 8.3 8.4 8.5 8.6 }
elseif($Refined) { & python "$PSScriptRoot/format_export.py" $dir --frequencies 10 }
else { & python "$PSScriptRoot/format_export.py" $dir }
exit $LASTEXITCODE
