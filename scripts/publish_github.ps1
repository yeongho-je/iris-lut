# One-click GitHub publish & release script for IRIS — AI Color Grading
# Run after logging in once via: gh auth login
# Optional: pass -ModelRoot "<folder containing iris-cinema-base & iris-illust-base>" or set $env:IRIS_MODEL_ROOT
param(
  [string]$ModelRoot = $env:IRIS_MODEL_ROOT,
  [string]$RepoOwner = "yeongho-je",
  [string]$RepoName = "iris-lut"
)
$ErrorActionPreference = "Stop"

$GhCmd = Get-Command gh -ErrorAction SilentlyContinue
$GhFallback = Join-Path $env:ProgramFiles "GitHub CLI\gh.exe"
$GhExe = if ($GhCmd) {
  $GhCmd.Source
} elseif (Test-Path $GhFallback) {
  $GhFallback
} else {
  throw "GitHub CLI (gh) not found."
}

$FullRepo = "$RepoOwner/$RepoName"
$RepoRoot = Split-Path -Parent $PSScriptRoot

Write-Host "1) Checking GitHub authentication..." -ForegroundColor Cyan
& $GhExe auth status

Write-Host "2) Creating public repository $FullRepo and pushing main..." -ForegroundColor Cyan
Set-Location $RepoRoot
& $GhExe repo create $FullRepo --public --source=. --remote=origin --push --description "IRIS — Neural 16/32-bit HDR AI Color Grading Engine & zero-server WebGL2 3D LUT Studio"

Write-Host "3) Setting GitHub Pages to GitHub Actions and triggering deploy..." -ForegroundColor Cyan
& $GhExe api --method POST "repos/$FullRepo/pages" -f build_type="workflow" 2>$null | Out-Null
& $GhExe workflow run pages.yml --repo $FullRepo

if ($ModelRoot -and (Test-Path $ModelRoot)) {
  Write-Host "4) Uploading ONNX / FP16 checkpoints to v1.0.0 Release..." -ForegroundColor Cyan
  $Assets = @(
    (Join-Path $ModelRoot "iris-cinema-base\iris-cinema-base.onnx"),
    (Join-Path $ModelRoot "iris-cinema-base\iris-cinema-base.fp16.npz"),
    (Join-Path $ModelRoot "iris-illust-base\iris-illust-base.onnx"),
    (Join-Path $ModelRoot "iris-illust-base\iris-illust-base.fp16.npz")
  ) | Where-Object { Test-Path $_ }
  if ($Assets.Count -gt 0) {
    & $GhExe release create v1.0.0 @Assets `
      --repo $FullRepo `
      --title "IRIS v1.0.0 — Neural 3D LUT Checkpoints" `
      --notes "Official checkpoints: iris-cinema-base (Oklab ΔE 3.94) and iris-illust-base (Oklab ΔE 3.64)."
  } else {
    Write-Host "No release checkpoint assets found under $ModelRoot (skipping release upload)." -ForegroundColor Yellow
  }
} else {
  Write-Host "4) Skipping v1.0.0 Release upload (set -ModelRoot or IRIS_MODEL_ROOT to attach ONNX/FP16 checkpoints)." -ForegroundColor Yellow
}

Write-Host "DONE!" -ForegroundColor Green
Write-Host "Repo : https://github.com/$FullRepo"
Write-Host "Demo : https://$RepoOwner.github.io/$RepoName/"
