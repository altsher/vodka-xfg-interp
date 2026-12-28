# VODKA XFG Interp v1 (final release; code v58) - launcher template
# Usage:
#   Copy vodka.exe and this script into your existing VODKA 0.7.0 folder, then:
#   powershell -ExecutionPolicy Bypass -File .\launch_xfg.ps1 -GameExe "D:\path\to\Game\game_scarlett_master.exe"
#   If this script is kept elsewhere, pass -VodkaDir "C:\path\to\VODKA".
# If you already have a working VODKA launch script, keep it and just add the five LARP_* lines below.
param(
    [string]$GameExe = $env:VODKA_GAME_EXE,
    [string]$VodkaDir = $PSScriptRoot,
    [int]$Target = 120
)

$ErrorActionPreference = 'Stop'
$VodkaDir = [System.IO.Path]::GetFullPath($VodkaDir)
$exe = Join-Path $VodkaDir 'vodka.exe'
if (-not (Test-Path -LiteralPath $exe)) { throw "vodka.exe not found in VodkaDir: $VodkaDir" }

$looksLikeVodka = $false
foreach ($marker in @('D3D12', 'fsr', 'bindings.ini', 'vodka-launcher.exe')) {
    if (Test-Path -LiteralPath (Join-Path $VodkaDir $marker)) { $looksLikeVodka = $true; break }
}
if (-not $looksLikeVodka) {
    throw "VodkaDir does not look like a VODKA 0.7.0 installation (no D3D12/fsr/bindings.ini/vodka-launcher.exe found): $VodkaDir. Copy vodka.exe and launch_xfg.ps1 into your VODKA folder, or pass -VodkaDir 'C:\path\to\VODKA'."
}

if (-not $GameExe) {
    throw 'Set -GameExe "D:\path\to\Game\game_scarlett_master.exe" (or the VODKA_GAME_EXE environment variable).'
}
if (-not (Test-Path -LiteralPath $GameExe)) { throw "Game executable not found: $GameExe" }

# XFG v1 quality mode: interpolation from the newer frame C, one-frame buffer (default on).
$env:LARP_FG_XFG             = '1'
$env:LARP_SWAP_BUFFERS       = '3'
$env:LARP_XFG_INTERP_TARGET  = "$Target"
$env:LARP_XFG_INTERP_DUAL    = '1'
$env:LARP_XFG_DUAL_SPLATNEW  = '1'

# Use the FSR runtime shipped beside VODKA unless already set.
if (-not $env:LARP_FSR_PATH) {
    $fsr = Join-Path $VodkaDir 'fsr'
    if (Test-Path -LiteralPath $fsr) { $env:LARP_FSR_PATH = $fsr }
}

# Add your usual VODKA environment here if needed, for example:
# $env:LARP_RESOLUTION = '1664x936'
# $env:LARP_FRAME_RATE = '60'
# $env:LARP_ARENA_KEEP = '0'

Write-Host "Launching VODKA XFG v1 from $VodkaDir"
Write-Host "Game: $GameExe (target $Target pictures/s)"
$log = Join-Path $VodkaDir 'vodka-play.log'
$err = "$log.err"
$p = Start-Process -FilePath $exe -ArgumentList @('run', "`"$GameExe`"", '--execute', '--console', 'series-s') -WorkingDirectory $VodkaDir -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError $err
$null = $p.Handle
$p.WaitForExit()
$code = $p.ExitCode
if (Test-Path -LiteralPath $err) {
    Get-Content -LiteralPath $err | Add-Content -LiteralPath $log
    Remove-Item -LiteralPath $err -ErrorAction SilentlyContinue
}
exit $code
