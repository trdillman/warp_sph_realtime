param([string]$phase, [string]$tag, [int]$cap)
$H = '%USERPROFILE%\projects\direct-draw-addon-20261223'
$O = "$H\runs\$tag"
New-Item -ItemType Directory -Force $O | Out-Null
foreach ($k in 'RESOURCES','CONFIG','SCRIPTS','DATAFILES','EXTENSIONS') { Set-Item "env:BLENDER_USER_$k" "$H\profile\$($k.ToLower())" }
$env:DD_OUT = $O; $env:DD_PHASE = $phase; $env:DD_TIMEOUT = "$($cap - 10)"
$env:PYTHONDONTWRITEBYTECODE = '1'
bgate run --class shared --local --wait 900 --max-seconds $cap --label "addon-direct-$tag" --session "claude:011SW2eANk44g3Xw4ZnfNYjS" `
  --blender "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" --report "$O\bgate.json" -- `
  --factory-startup --gpu-backend vulkan --enable-event-simulate --window-geometry 0 0 1280 720 `
  --python "$H\addon_check.py" *> "$O\stdout.log"
"exit=$LASTEXITCODE" | Tee-Object "$O\exit.txt"
