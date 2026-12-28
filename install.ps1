# VOX Air installer for Windows. Everything stays inside this folder; run it again to repair or update.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Fail($text) { Write-Host "`n$text" -ForegroundColor Red; exit 1 }
function Run { & $args[0] $args[1..($args.Count - 1)]; if ($LASTEXITCODE -ne 0) { Fail 'インストールの途中で失敗しました。インターネットの接続と空き容量を確かめて、もう一度実行してください。' } }

$gpu = $null
try { $gpu = (& nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | Select-Object -First 1) } catch {}
if (-not $gpu) { Fail 'NVIDIAのGPUかドライバーが見つかりません。先にNVIDIAのドライバーを入れてください。' }
$name, $cap = $gpu -split ',\s*'
Write-Host "GPU: $name"
if ((Get-Item .).PSDrive.Free -lt 18GB) { Write-Host '注意：空き容量が18GBより少ないようです。途中で止まるかもしれません。' -ForegroundColor Yellow }
if ($PSScriptRoot.Length -gt 80) { Write-Host '注意：フォルダーの場所が深すぎます。C:\vox-air のような短い場所がおすすめです。' -ForegroundColor Yellow }

$env:UV_CACHE_DIR = "$PSScriptRoot\.tools\cache"
$env:UV_PYTHON_INSTALL_DIR = "$PSScriptRoot\.tools\python"
$uv = "$PSScriptRoot\.tools\uv.exe"
$py = "$PSScriptRoot\.venv\Scripts\python.exe"
if (-not (Test-Path $uv)) {
  Write-Host '道具（uv）を用意しています…'
  New-Item -ItemType Directory -Force .tools | Out-Null
  $zip = "$PSScriptRoot\.tools\uv.zip"
  $ProgressPreference = 'SilentlyContinue'
  [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
  Invoke-WebRequest -UseBasicParsing 'https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip' -OutFile $zip
  Expand-Archive -Force $zip .tools
  Remove-Item $zip
  if (-not (Test-Path $uv)) { Fail '道具（uv）を用意できませんでした。' }
}
if (-not (Test-Path $py)) { Run $uv venv -q --python 3.11 .venv }

# GTX 10 series and older need the CUDA 12.6 build of PyTorch.
$cuda = if ([int]($cap -split '\.')[0] -ge 7) { 'cu128' } else { 'cu126' }
Write-Host 'PyTorchを入れています（約3GB。数分かかります）…'
Run $uv pip install -q --python $py torch==2.8.0 torchaudio==2.8.0 --index-url "https://download.pytorch.org/whl/$cuda"
Write-Host 'そのほかの部品を入れています…'
Run $uv pip install -q --python $py -r requirements.txt
Run $uv pip install -q --python $py --no-deps voxcpm==2.0.3
& $py -c 'import torch; assert torch.cuda.is_available()'
if ($LASTEXITCODE -ne 0) { Fail 'PyTorchからGPUを使えませんでした。NVIDIAのドライバーを新しくしてから、もう一度実行してください。' }
Remove-Item -Recurse -Force .tools\cache -ErrorAction SilentlyContinue
Write-Host "`n準備ができました。start.bat をダブルクリックすると始まります。" -ForegroundColor Green
