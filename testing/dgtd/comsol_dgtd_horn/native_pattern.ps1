param([string]$RunDir, [string]$DestDir, [string]$ComsolRoot="C:/Program Files/COMSOL/COMSOL64/Multiphysics", [string]$Python="python")
$ErrorActionPreference="Stop"
$dir=(Resolve-Path $RunDir).Path
& "$ComsolRoot/java/win64/jre/bin/javac.exe" -proc:none -cp "$ComsolRoot/plugins/*" -d $dir "$PSScriptRoot/NativeHornPattern.java"
if ($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
Push-Location $dir
try {
    & "$ComsolRoot/bin/win64/comsolbatch.exe" -np 5 -prefsdir "$dir/prefs" -tmpdir "$dir/tmp" -configuration "$dir/config" -inputfile "$dir/NativeHornPattern.class" -outputfile "$dir/native_pattern.mph" -batchlog "$dir/native_pattern.log" *> "$dir/native_pattern_console.log"
} finally {Pop-Location}
if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
& $Python "$PSScriptRoot/native_output.py" $dir $DestDir
exit $LASTEXITCODE
