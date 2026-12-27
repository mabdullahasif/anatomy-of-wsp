$ErrorActionPreference = "Stop"

Write-Host "=== Hardware & Disk Check ==="
$drive = [System.IO.DriveInfo]::new("E")
Write-Host ("E:\ Free Space: {0:N2} GB" -f ($drive.AvailableFreeSpace / 1GB))
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if (-not (Test-Path "E:\wsp-rtx5060\.venv\Scripts\python.exe")) {
    Write-Host "Creating venv E:\wsp-rtx5060\.venv..."
    python -m venv E:\wsp-rtx5060\.venv
}

$py = "E:\wsp-rtx5060\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip

Write-Host "Installing PyTorch CUDA (cu130, fallback cu128)..."
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cu130
if ($LASTEXITCODE -ne 0) {
    Write-Warning "cu130 install failed; trying cu128..."
    & $py -m pip install torch --index-url https://download.pytorch.org/whl/cu128
}

Write-Host "Installing ML & evaluation dependencies..."
& $py -m pip install "transformers>=4.55" "datasets>=3.0" "accelerate>=1.0" "peft>=0.14" "sympy" "matplotlib" "tqdm" "safetensors" "numpy" "scipy" "scikit-learn"

Write-Host "=== Verifying CUDA + bf16 on RTX 5060 ==="
& $py -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'available:', torch.cuda.is_available()); assert torch.cuda.is_available(); print('device:', torch.cuda.get_device_name(0), 'cap:', torch.cuda.get_device_capability(0)); a=torch.randn(1024,1024,device='cuda',dtype=torch.bfloat16); c=a@a; print('bf16 matmul ok:', c.norm().item())"
