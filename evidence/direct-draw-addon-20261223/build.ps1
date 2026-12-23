$H = '%USERPROFILE%\projects\direct-draw-addon-20261223'
foreach ($k in 'RESOURCES','CONFIG','SCRIPTS','DATAFILES','EXTENSIONS') { Set-Item "env:BLENDER_USER_$k" "$H\profile\$($k.ToLower())" }
$env:BGATE_SESSION = 'claude:011SW2eANk44g3Xw4ZnfNYjS'; $env:BGATE_MAX_SECONDS = '90'; $env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location "$H\repo"
git pull -q --ff-only 2>&1
git log --oneline -1
python scripts\build_extension.py --install --blender 'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe' *> "$H\build.log"
"build=$LASTEXITCODE"
Select-String -Path "$H\build.log" -Pattern 'sha256|STATUS|Error' | Select-Object -Last 4
