param([switch]$SkipPaddle)

# Cài môi trường riêng trên PC; không sửa các venv của ThinkPad.
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $projectRoot
function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    $previousErrorActionPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $Program @Arguments
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }
    if ($exitCode -ne 0) { throw "Command failed: $Program $Arguments (exit $exitCode)" }
}
function New-ProjectVenv {
    param([string]$Folder)
    $seedPython = @(
        '.venv-train-torch\Scripts\python.exe',
        '.venv-benchmark\Scripts\python.exe',
        '.venv-train-paddle\Scripts\python.exe'
    ) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if ($seedPython) {
        Invoke-Checked $seedPython @('-m', 'venv', $Folder)
    } else {
        Invoke-Checked 'py' @('-3.11', '-m', 'venv', $Folder)
    }
}
$gpuNames = & nvidia-smi --query-gpu=name --format=csv,noheader
if ($LASTEXITCODE -ne 0 -or ($gpuNames -join ' ') -notmatch '\bRTX\s+5070\b') {
    throw 'Setup requires the home PC RTX 5070; no GPU packages have been installed.'
}
$previousProfile = $env:VN_LPR_OCR_CONFIG
$profileFile = 'configs/ocr/vnlp_training.json'
$env:VN_LPR_OCR_CONFIG = Join-Path $projectRoot $profileFile
try {
foreach ($folder in @('.venv-train-torch', '.venv-benchmark')) {
    if (!(Test-Path -LiteralPath "$folder\Scripts\python.exe")) {
        New-ProjectVenv $folder
    }
    Invoke-Checked "$folder\Scripts\python.exe" @('-m', 'pip', 'install', '--upgrade', 'pip')
}
$torchPy = Join-Path $projectRoot '.venv-train-torch\Scripts\python.exe'
Invoke-Checked $torchPy @('-m','pip','install','torch==2.8.0','torchvision==0.23.0','--index-url','https://download.pytorch.org/whl/cu128')
Invoke-Checked $torchPy @('-m','pip','install','-r','requirements/pc-torch.txt')
Invoke-Checked '.venv-benchmark\Scripts\python.exe' @('-m','pip','install','-r','requirements/pc-benchmark.txt')
Invoke-Checked $torchPy @('-m','ocr.adaptation.preflight','torch')

if (!$SkipPaddle) {
    if (!(Test-Path -LiteralPath '.venv-train-paddle\Scripts\python.exe')) {
        New-ProjectVenv '.venv-train-paddle'
    }
    if (!(Test-Path -LiteralPath '.venv-paddle-export\Scripts\python.exe')) {
        New-ProjectVenv '.venv-paddle-export'
    }
    $paddlePy = Join-Path $projectRoot '.venv-train-paddle\Scripts\python.exe'
    $paddleExportPy = Join-Path $projectRoot '.venv-paddle-export\Scripts\python.exe'
    Invoke-Checked $paddlePy @('-m','pip','install','--upgrade','pip')
    Invoke-Checked $paddleExportPy @('-m','pip','install','--upgrade','pip')
    Invoke-Checked $paddlePy @('-m','pip','install','paddlepaddle-gpu==3.2.2','--index-url','https://www.paddlepaddle.org.cn/packages/stable/cu129/','--extra-index-url','https://pypi.org/simple')
    Invoke-Checked $paddlePy @('-m','pip','install','-r','requirements/pc-paddle.txt')
    Invoke-Checked $paddlePy @('-m','pip','uninstall','-y','paddle2onnx')
    Invoke-Checked $paddleExportPy @('-m','pip','install','paddlepaddle==3.1.1','--index-url','https://www.paddlepaddle.org.cn/packages/stable/cpu/','--extra-index-url','https://pypi.org/simple')
    Invoke-Checked $paddleExportPy @('-m','pip','install','-r','requirements/pc-paddle.txt')
    Invoke-Checked $paddleExportPy @('-m','pip','install','--force-reinstall','--no-deps','numpy==1.26.4')
    Invoke-Checked $paddleExportPy @('-m','pip','install','-r','requirements/pc-paddle-export.txt')
    Invoke-Checked $paddlePy @('-m','ocr.adaptation.preflight','paddle')
}
$env:KERAS_BACKEND = 'torch'
Invoke-Checked $torchPy @('-m','ocr.adaptation.preflight','sources')
Invoke-Checked $torchPy @('-m','ipykernel','install','--user','--name','vn-lpr-train-pc','--display-name','VN-LPR PC training')
Invoke-Checked '.venv-benchmark\Scripts\python.exe' @('-m','ipykernel','install','--user','--name','vn-lpr-benchmark-pc','--display-name','VN-LPR CPU benchmark')
Write-Output 'Setup complete. See docs/vnlp_pc_handoff.md for the VNLP prerequisites and notebook 09.'
} finally {
    if ($null -eq $previousProfile) { Remove-Item Env:VN_LPR_OCR_CONFIG -ErrorAction SilentlyContinue }
    else { $env:VN_LPR_OCR_CONFIG = $previousProfile }
}
