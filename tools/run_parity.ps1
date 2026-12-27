# run_parity.ps1 - Cross-compiler parity runner for UDecimal
# Compiles and runs udecimal_battery across every available compiler on this
# machine (MSYS2 g++, MSVC cl.exe, Clang, WSL g++, CUDA nvcc) and verifies
# bit-exact TRANSCRIPT_SHA256 and BATCH_SHA256 parity.
param(
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$OutReport = ""
)

$ErrorActionPreference = "Continue"
$BuildDir = Join-Path $RepoRoot "build\parity"
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

$Src = Join-Path $RepoRoot "src\udecimal_battery.cpp"
$Inc = Join-Path $RepoRoot "include"
$Results = @()
$CudaLine = ""

function Parse-Result {
    param([string]$Name, [string]$Text, [int]$ExitCode)
    $tx = if ($Text -match "TRANSCRIPT_SHA256=([0-9a-f]{64})") { $Matches[1] } else { "MISSING" }
    $bx = if ($Text -match "BATCH_SHA256=([0-9a-f]{64})") { $Matches[1] } else { "MISSING" }
    $ch = if ($Text -match "checks=(\d+)") { $Matches[1] } else { "?" }
    $fl = if ($Text -match "fails=(\d+)") { $Matches[1] } else { "?" }
    $bk = if ($Text -match "backend=(\w+)") { $Matches[1] } else { "?" }
    $ms = if ($Text -match "elapsed_ms=([0-9.]+)") { $Matches[1] } else { "?" }
    [PSCustomObject]@{
        Target = $Name; ExitCode = $ExitCode; Checks = $ch; Fails = $fl;
        Backend = $bk; ElapsedMs = $ms; Transcript = $tx; Batch = $bx
    }
}

Write-Host "=== UDecimal Cross-Compiler Parity Runner ==="
Write-Host "RepoRoot: $RepoRoot"

# 1. MSYS2 g++ (Scalar default + Opt-in AVX-512 build + 1 MB stack test)
$Gpp = "C:\msys64\ucrt64\bin\g++.exe"
if (Test-Path $Gpp) {
    $env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
    $ExeS = Join-Path $BuildDir "ub_mingw_scalar.exe"
    & $Gpp -std=c++17 -O2 -Wall -Wextra -Wpedantic "-I$Inc" $Src -o $ExeS "-Wl,--stack,1048576"
    if ($LASTEXITCODE -eq 0) {
        $out = (& $ExeS --quiet-hash --test-large-n 2>&1) -join [Environment]::NewLine
        $Results += Parse-Result "MinGW g++ (scalar, 1MB stack)" $out $LASTEXITCODE
    }
    $ExeA = Join-Path $BuildDir "ub_mingw_avx512.exe"
    & $Gpp -std=c++17 -O2 -Wall -Wextra -Wpedantic -DUDEC_ENABLE_AVX512 "-I$Inc" $Src -o $ExeA
    if ($LASTEXITCODE -eq 0) {
        $out = (& $ExeA --backend auto --quiet-hash 2>&1) -join [Environment]::NewLine
        $Results += Parse-Result "MinGW g++ (AVX512 opt-in, auto)" $out $LASTEXITCODE
    }
}

# 2. Clang++ (if installed)
$Clang = Get-Command clang++ -ErrorAction SilentlyContinue
if ($Clang) {
    $ExeC = Join-Path $BuildDir "ub_clang_scalar.exe"
    & $Clang.Source -std=c++17 -O2 -Wall -Wextra -Wpedantic "-I$Inc" $Src -o $ExeC
    if ($LASTEXITCODE -eq 0) {
        $out = (& $ExeC --quiet-hash 2>&1) -join [Environment]::NewLine
        $Results += Parse-Result "Clang++ (scalar)" $out $LASTEXITCODE
    }
}

# 3. MSVC cl.exe via vswhere + VsDevCmd.bat
$VsWhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $VsWhere) {
    $VsPath = & $VsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    $VsDevCmd = Join-Path $VsPath "Common7\Tools\VsDevCmd.bat"
    if (Test-Path $VsDevCmd) {
        $ExeM = Join-Path $BuildDir "ub_msvc_scalar.exe"
        $Cmd = ('"{0}" -arch=x64 -no_logo >nul && cl /nologo /std:c++17 /O2 /W4 /EHsc /I"{1}" "{2}" /Fe:"{3}" /link /STACK:1048576' -f $VsDevCmd, $Inc, $Src, $ExeM)
        cmd /c $Cmd | Out-Null
        if (Test-Path $ExeM) {
            $out = (& $ExeM --quiet-hash --test-large-n 2>&1) -join [Environment]::NewLine
            $Results += Parse-Result "MSVC cl.exe /W4 (scalar, 1MB stack)" $out $LASTEXITCODE
        }
        $ExeMA = Join-Path $BuildDir "ub_msvc_avx512.exe"
        $CmdA = ('"{0}" -arch=x64 -no_logo >nul && cl /nologo /std:c++17 /O2 /W4 /EHsc /DUDEC_ENABLE_AVX512=1 /I"{1}" "{2}" /Fe:"{3}"' -f $VsDevCmd, $Inc, $Src, $ExeMA)
        cmd /c $CmdA | Out-Null
        if (Test-Path $ExeMA) {
            $out = (& $ExeMA --backend avx512 --quiet-hash 2>&1) -join [Environment]::NewLine
            $Results += Parse-Result "MSVC cl.exe /W4 (AVX512 opt-in, fallback)" $out $LASTEXITCODE
        }
    }
}

# 4. WSL g++ (if installed)
$Wsl = Get-Command wsl -ErrorAction SilentlyContinue
if ($Wsl) {
    $WslRepo = (& wsl -d Ubuntu-TensorOS -- wslpath -u ($RepoRoot -replace '\\', '/') 2>$null)
    if ($WslRepo) {
        $WslRepo = $WslRepo.Trim()
        $WslOut = (& wsl -d Ubuntu-TensorOS -- bash -lc "g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -I'$WslRepo/include' '$WslRepo/src/udecimal_battery.cpp' -o /tmp/ub_wsl_scalar && ulimit -s 1024 && /tmp/ub_wsl_scalar --quiet-hash --test-large-n" 2>&1) -join [Environment]::NewLine
        $Results += Parse-Result "WSL Ubuntu g++ (scalar, 1MB stack)" $WslOut $LASTEXITCODE
    }
}

# 5. CUDA nvcc live GPU parity (if installed)
$Nvcc = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\nvcc.exe"
$CudaSrc = Join-Path $RepoRoot "cuda\udecimal_cuda_parity.cu"
if ((Test-Path $Nvcc) -and (Test-Path $VsWhere) -and (Test-Path $CudaSrc)) {
    $VsPath = & $VsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    $VsDevCmd = Join-Path $VsPath "Common7\Tools\VsDevCmd.bat"
    $ExeCuda = Join-Path $BuildDir "udecimal_cuda_parity.exe"
    $Cmd = ('"{0}" -arch=x64 -no_logo >nul && "{1}" -std=c++17 -O2 -arch=sm_86 -DUDEC_ENABLE_CUDA=1 -I"{2}" "{3}" -o "{4}"' -f $VsDevCmd, $Nvcc, $Inc, $CudaSrc, $ExeCuda)
    cmd /c $Cmd | Out-Null
    if (Test-Path $ExeCuda) {
        $out = (& $ExeCuda 2>&1) -join [Environment]::NewLine
        $csha = if ($out -match "CUDA_SHA256=([0-9a-f]{64})") { $Matches[1] } else { "MISSING" }
        $ch = if ($out -match "checks=(\d+)") { $Matches[1] } else { "?" }
        $fl = if ($out -match "fails=(\d+)") { $Matches[1] } else { "?" }
        $gpu = if ($out -match "GPU Device\s*:\s*(.+)") { $Matches[1].Trim() } else { "CUDA GPU" }
        $CudaLine = "CUDA GPU Parity ($gpu): checks=$ch fails=$fl CUDA_SHA256=$csha"
        Write-Host $CudaLine
    }
}

$Table = $Results | Format-Table Target, Checks, Fails, Backend, ElapsedMs, Transcript, Batch -AutoSize | Out-String
Write-Host $Table

$UniqueTx = @($Results | Select-Object -ExpandProperty Transcript -Unique)
$UniqueBx = @($Results | Select-Object -ExpandProperty Batch -Unique)
$Ok = ($UniqueTx.Count -eq 1 -and $UniqueTx[0] -ne "MISSING" -and $UniqueBx.Count -eq 1 -and $UniqueBx[0] -ne "MISSING" -and (@($Results | Where-Object { $_.Fails -ne "0" }).Count -eq 0))
$Summary = if ($Ok) { "PARITY PASS: all $($Results.Count) targets matched bit-for-bit!" } else { "PARITY CHECK FAILED: review rows above." }
Write-Host $Summary
if ($OutReport) { $Extra = if ($CudaLine) { $CudaLine + [Environment]::NewLine + [Environment]::NewLine } else { "" }; ($Table + [Environment]::NewLine + $Extra + $Summary + [Environment]::NewLine) | Set-Content -Path $OutReport -Encoding UTF8 }
exit $(if ($Ok) { 0 } else { 1 })
