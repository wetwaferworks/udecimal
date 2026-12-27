# run_parity.ps1 - Cross-compiler parity runner for UDecimal
# Compiles and runs udecimal_battery across every available compiler on this
# machine (g++/MinGW, MSVC cl.exe, Clang, WSL g++, CUDA nvcc) and verifies
# bit-exact SHA-256 parity across all suites including CUDA GPU parity.
param(
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$WslDistro = "",
    [string]$CudaArch = "native",
    [string]$OutReport = ""
)

$ErrorActionPreference = "Continue"
$BuildDir = Join-Path $RepoRoot "build\parity"
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

$Src = Join-Path $RepoRoot "src\udecimal_battery.cpp"
$Inc = Join-Path $RepoRoot "include"
$Results = @()
$CompileErrors = @()
$CudaLine = ""
$CudaOk = $true

function Parse-Result {
    param([string]$Name, [string]$Text, [int]$ExitCode)
    $tx = if ($Text -match "TRANSCRIPT_SHA256=([0-9a-f]{64})") { $Matches[1] } else { "MISSING" }
    $bx = if ($Text -match "BATCH_SHA256=([0-9a-f]{64})") { $Matches[1] } else { "MISSING" }
    $ax = if ($Text -match "ASYM_SHA256=([0-9a-f]{64})") { $Matches[1] } else { "MISSING" }
    $ux = if ($Text -match "UMATRIX_SHA256=([0-9a-f]{64})") { $Matches[1] } else { "MISSING" }
    $lx = if ($Text -match "LOSSLESS_SHA256=([0-9a-f]{64})") { $Matches[1] } else { "MISSING" }
    $ch = if ($Text -match "checks=(\d+)") { $Matches[1] } else { "?" }
    $fl = if ($Text -match "fails=(\d+)") { $Matches[1] } else { "?" }
    $bk = if ($Text -match "backend=(\w+)") { $Matches[1] } else { "?" }
    $ms = if ($Text -match "elapsed_ms=([0-9.]+)") { $Matches[1] } else { "?" }
    [PSCustomObject]@{
        Target = $Name; ExitCode = $ExitCode; Checks = $ch; Fails = $fl;
        Backend = $bk; ElapsedMs = $ms; Transcript = $tx; Batch = $bx;
        Asym = $ax; UMatrix = $ux; Lossless = $lx
    }
}

Write-Host "=== UDecimal Cross-Compiler Parity Runner ==="
Write-Host "RepoRoot: $RepoRoot"

# 1. MSYS2 / PATH g++ (Scalar + AVX-512 + 1 MB stack test)
$GppCmd = Get-Command g++ -ErrorAction SilentlyContinue
$Gpp = if ($GppCmd) { $GppCmd.Source } elseif (Test-Path "C:\msys64\ucrt64\bin\g++.exe") { "C:\msys64\ucrt64\bin\g++.exe" } else { "" }
if ($Gpp -and (Test-Path $Gpp)) {
    $GppDir = Split-Path -Parent $Gpp
    $env:PATH = "$GppDir;$env:PATH"
    $ExeS = Join-Path $BuildDir "ub_mingw_scalar.exe"
    if (Test-Path $ExeS) { Remove-Item -Force $ExeS }
    & $Gpp -std=c++17 -O2 -Wall -Wextra -Wpedantic "-I$Inc" $Src -o $ExeS "-Wl,--stack,1048576"
    if ($LASTEXITCODE -eq 0 -and (Test-Path $ExeS)) {
        $out = (& $ExeS --quiet-hash --test-large-n 2>&1) -join [Environment]::NewLine
        $Results += Parse-Result "MinGW g++ (scalar, 1MB stack)" $out $LASTEXITCODE
    } else {
        $CompileErrors += "MinGW g++ (scalar) failed to compile (exit=$LASTEXITCODE)"
    }
    $ExeA = Join-Path $BuildDir "ub_mingw_avx512.exe"
    if (Test-Path $ExeA) { Remove-Item -Force $ExeA }
    & $Gpp -std=c++17 -O2 -Wall -Wextra -Wpedantic -DUDEC_ENABLE_AVX512 "-I$Inc" $Src -o $ExeA
    if ($LASTEXITCODE -eq 0 -and (Test-Path $ExeA)) {
        $out = (& $ExeA --backend auto --quiet-hash 2>&1) -join [Environment]::NewLine
        $Results += Parse-Result "MinGW g++ (AVX512, auto)" $out $LASTEXITCODE
    } else {
        $CompileErrors += "MinGW g++ (AVX512) failed to compile (exit=$LASTEXITCODE)"
    }
}

# 2. Clang++ (if installed)
$Clang = Get-Command clang++ -ErrorAction SilentlyContinue
if ($Clang) {
    $ExeC = Join-Path $BuildDir "ub_clang_scalar.exe"
    if (Test-Path $ExeC) { Remove-Item -Force $ExeC }
    & $Clang.Source -std=c++17 -O2 -Wall -Wextra -Wpedantic "-I$Inc" $Src -o $ExeC
    if ($LASTEXITCODE -eq 0 -and (Test-Path $ExeC)) {
        $out = (& $ExeC --quiet-hash 2>&1) -join [Environment]::NewLine
        $Results += Parse-Result "Clang++ (scalar)" $out $LASTEXITCODE
    } else {
        $CompileErrors += "Clang++ (scalar) failed to compile (exit=$LASTEXITCODE)"
    }
}

# 3. MSVC cl.exe via vswhere + VsDevCmd.bat
$VsWhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $VsWhere) {
    $VsPath = & $VsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    $VsDevCmd = if ($VsPath) { Join-Path $VsPath "Common7\Tools\VsDevCmd.bat" } else { "" }
    if ($VsDevCmd -and (Test-Path $VsDevCmd)) {
        $ExeM = Join-Path $BuildDir "ub_msvc_scalar.exe"
        if (Test-Path $ExeM) { Remove-Item -Force $ExeM }
        $Cmd = ('"{0}" -arch=x64 -no_logo >nul && cl /nologo /std:c++17 /O2 /W4 /EHsc /I"{1}" "{2}" /Fe:"{3}" /link /STACK:1048576' -f $VsDevCmd, $Inc, $Src, $ExeM)
        cmd /c $Cmd | Out-Null
        if ($LASTEXITCODE -eq 0 -and (Test-Path $ExeM)) {
            $out = (& $ExeM --quiet-hash --test-large-n 2>&1) -join [Environment]::NewLine
            $Results += Parse-Result "MSVC cl.exe /W4 (scalar, 1MB stack)" $out $LASTEXITCODE
        } else {
            $CompileErrors += "MSVC cl.exe (scalar) failed to compile (exit=$LASTEXITCODE)"
        }
        $ExeMA = Join-Path $BuildDir "ub_msvc_avx512.exe"
        if (Test-Path $ExeMA) { Remove-Item -Force $ExeMA }
        $CmdA = ('"{0}" -arch=x64 -no_logo >nul && cl /nologo /std:c++17 /O2 /W4 /EHsc /DUDEC_ENABLE_AVX512=1 /I"{1}" "{2}" /Fe:"{3}"' -f $VsDevCmd, $Inc, $Src, $ExeMA)
        cmd /c $CmdA | Out-Null
        if ($LASTEXITCODE -eq 0 -and (Test-Path $ExeMA)) {
            $out = (& $ExeMA --backend avx512 --quiet-hash 2>&1) -join [Environment]::NewLine
            $Results += Parse-Result "MSVC cl.exe /W4 (AVX512, fallback)" $out $LASTEXITCODE
        } else {
            $CompileErrors += "MSVC cl.exe (AVX512) failed to compile (exit=$LASTEXITCODE)"
        }
    }
}

# 4. WSL g++ (auto-detect default distro unless -WslDistro is supplied)
$Wsl = Get-Command wsl -ErrorAction SilentlyContinue
if ($Wsl) {
    $WslArgs = @()
    if ($WslDistro) { $WslArgs += @("-d", $WslDistro) }
    $WslRepo = (& wsl @WslArgs -- wslpath -u ($RepoRoot -replace '\\', '/') 2>$null)
    if ($LASTEXITCODE -eq 0 -and $WslRepo) {
        $WslRepo = ($WslRepo | Select-Object -Last 1).Trim()
        $WslOut = (& wsl @WslArgs -- bash -lc "g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -I'$WslRepo/include' '$WslRepo/src/udecimal_battery.cpp' -o /tmp/ub_wsl_scalar && ulimit -s 1024 && /tmp/ub_wsl_scalar --quiet-hash --test-large-n" 2>&1) -join [Environment]::NewLine
        if ($LASTEXITCODE -eq 0) {
            $Results += Parse-Result "WSL g++ (scalar, 1MB stack)" $WslOut $LASTEXITCODE
        } else {
            $CompileErrors += "WSL g++ failed (exit=$LASTEXITCODE)"
        }
    }
}

# 5. CUDA nvcc live GPU parity (discovered via PATH / CUDA_PATH / Toolkit dir)
$Nvcc = ""
$NvccCmd = Get-Command nvcc -ErrorAction SilentlyContinue
if ($NvccCmd) { $Nvcc = $NvccCmd.Source }
elseif ($env:CUDA_PATH -and (Test-Path (Join-Path $env:CUDA_PATH "bin\nvcc.exe"))) { $Nvcc = Join-Path $env:CUDA_PATH "bin\nvcc.exe" }
else {
    $FoundNvcc = Get-ChildItem -Path "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" -Recurse -Filter nvcc.exe -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1
    if ($FoundNvcc) { $Nvcc = $FoundNvcc.FullName }
}
$CudaSrc = Join-Path $RepoRoot "cuda\udecimal_cuda_parity.cu"
if ($Nvcc -and (Test-Path $Nvcc) -and (Test-Path $VsWhere) -and (Test-Path $CudaSrc)) {
    $VsPath = & $VsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    $VsDevCmd = Join-Path $VsPath "Common7\Tools\VsDevCmd.bat"
    $ExeCuda = Join-Path $BuildDir "udecimal_cuda_parity.exe"
    if (Test-Path $ExeCuda) { Remove-Item -Force $ExeCuda }
    $ArchFlag = if ($CudaArch -eq "native") { "-arch=native" } else { "-arch=sm_$CudaArch" }
    $Cmd = ('"{0}" -arch=x64 -no_logo >nul && "{1}" -std=c++17 -O2 {2} -DUDEC_ENABLE_CUDA=1 -I"{3}" "{4}" -o "{5}"' -f $VsDevCmd, $Nvcc, $ArchFlag, $Inc, $CudaSrc, $ExeCuda)
    cmd /c $Cmd | Out-Null
    if ($LASTEXITCODE -eq 0 -and (Test-Path $ExeCuda)) {
        $out = (& $ExeCuda 2>&1) -join [Environment]::NewLine
        $ce = $LASTEXITCODE
        $csha = if ($out -match "CUDA_SHA256=([0-9a-f]{64})") { $Matches[1] } else { "MISSING" }
        $ch = if ($out -match "checks=(\d+)") { $Matches[1] } else { "?" }
        $fl = if ($out -match "fails=(\d+)") { $Matches[1] } else { "?" }
        $gpu = if ($out -match "GPU Device\s*:\s*(.+)") { $Matches[1].Trim() } else { "CUDA GPU" }
        $CudaLine = "CUDA GPU Parity ($gpu): exit=$ce checks=$ch fails=$fl CUDA_SHA256=$csha"
        Write-Host $CudaLine
        $CudaOk = ($ce -eq 0 -and $csha -ne "MISSING" -and $fl -eq "0")
    } else {
        $CompileErrors += "CUDA nvcc failed to compile (exit=$LASTEXITCODE)"
        $CudaOk = $false
    }
}

$Table = $Results | Format-Table Target, Checks, Fails, Backend, ElapsedMs, Transcript -AutoSize | Out-String
Write-Host $Table
if ($CompileErrors.Count -gt 0) {
    foreach ($e in $CompileErrors) { Write-Host "BUILD ERROR: $e" }
}

$UniqueTx = @($Results | Select-Object -ExpandProperty Transcript -Unique)
$UniqueBx = @($Results | Select-Object -ExpandProperty Batch -Unique)
$UniqueAx = @($Results | Select-Object -ExpandProperty Asym -Unique)
$UniqueUx = @($Results | Select-Object -ExpandProperty UMatrix -Unique)
$UniqueLx = @($Results | Select-Object -ExpandProperty Lossless -Unique)
$Ok = (
    $Results.Count -gt 0 -and
    $CompileErrors.Count -eq 0 -and
    $CudaOk -and
    $UniqueTx.Count -eq 1 -and $UniqueTx[0] -ne "MISSING" -and
    $UniqueBx.Count -eq 1 -and $UniqueBx[0] -ne "MISSING" -and
    $UniqueAx.Count -eq 1 -and $UniqueAx[0] -ne "MISSING" -and
    $UniqueUx.Count -eq 1 -and $UniqueUx[0] -ne "MISSING" -and
    $UniqueLx.Count -eq 1 -and $UniqueLx[0] -ne "MISSING" -and
    (@($Results | Where-Object { $_.ExitCode -ne 0 -or $_.Fails -ne "0" }).Count -eq 0)
)
$Summary = if ($Ok) { "PARITY PASS: all $($Results.Count) CPU targets + CUDA matched bit-for-bit!" } else { "PARITY CHECK FAILED: review rows above." }
Write-Host $Summary
if ($OutReport) {
    $Extra = if ($CudaLine) { $CudaLine + [Environment]::NewLine + [Environment]::NewLine } else { "" }
    ($Table + [Environment]::NewLine + $Extra + $Summary + [Environment]::NewLine) | Set-Content -Path $OutReport -Encoding UTF8
}
exit $(if ($Ok) { 0 } else { 1 })
