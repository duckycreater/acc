param(
    [switch]$NoVenv,
    [switch]$Quiet
)

$ErrorActionPreference = "Stop"

$cacheDirs = @(
    "E:\acoustic_cache\tmp",
    "E:\acoustic_cache\numba",
    "E:\acoustic_cache\mpl",
    "E:\acoustic_cache\torch",
    "E:\acoustic_cache\scheduler",
    "E:\PythonCache\pip"
)

foreach ($dir in $cacheDirs) {
    if (-not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
    }
}

$env:TEMP = "E:\acoustic_cache\tmp"
$env:TMP = "E:\acoustic_cache\tmp"
$env:TMPDIR = "E:\acoustic_cache\tmp"
$env:NUMBA_CACHE_DIR = "E:\acoustic_cache\numba"
$env:MPLCONFIGDIR = "E:\acoustic_cache\mpl"
$env:TORCH_HOME = "E:\acoustic_cache\torch"
$env:XDG_CACHE_HOME = "E:\acoustic_cache"
$env:PIP_CACHE_DIR = "E:\PythonCache\pip"
$env:PIP_CONFIG_FILE = "NUL"
$env:ACOUSTIC_CACHE_DIR = "E:\acoustic_cache"
$env:ACOUSTIC_SCHEDULER_DIR = "E:\acoustic_cache\scheduler"

$env:PYTHONNOUSERSITE = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"

$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"

if (-not $NoVenv) {
    $venvRoot = "E:\acoustic_venv"
    $venvScripts = Join-Path $venvRoot "Scripts"
    $venvPython = Join-Path $venvScripts "python.exe"
    if (Test-Path -LiteralPath $venvPython) {
        $env:VIRTUAL_ENV = $venvRoot
        $pathParts = $env:PATH -split ";"
        if ($pathParts -notcontains $venvScripts) {
            $env:PATH = "$venvScripts;$env:PATH"
        }
    }
}

if (-not $Quiet) {
    Write-Host "[env_e_drive] TEMP=$($env:TEMP) TMPDIR=$($env:TMPDIR) NUMBA_CACHE_DIR=$($env:NUMBA_CACHE_DIR) MPLCONFIGDIR=$($env:MPLCONFIGDIR)"
    Write-Host "[env_e_drive] PIP_CACHE_DIR=$($env:PIP_CACHE_DIR) ACOUSTIC_SCHEDULER_DIR=$($env:ACOUSTIC_SCHEDULER_DIR)"
    Write-Host "[env_e_drive] Threads=1 PYTHONNOUSERSITE=$($env:PYTHONNOUSERSITE) VIRTUAL_ENV=$($env:VIRTUAL_ENV)"
}
