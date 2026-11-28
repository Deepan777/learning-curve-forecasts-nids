# Launch the Tier-2 analysis workers through WMI; finished scenario x repeat files are skipped (resumable).
param([int]$Workers = 6, [string]$Script = "tier2_worker.py", [string]$Tag = "tier2")
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path          # repository root
$py = if ($env:LCF_PYTHON) { $env:LCF_PYTHON } else { (Get-Command python).Source }   # Python with the packages of 04_Code/requirements.txt
$code = "$root\04_Code\revision"
$logs = "$root\06_Experiments\revision\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$env = "set OPENBLAS_NUM_THREADS=1&& set OMP_NUM_THREADS=1&& "
for ($w = 0; $w -lt $Workers; $w++) {
    $cmd = "cmd.exe /c `"$env`"$py`" -W ignore `"$code\$Script`" --worker $w --nworkers $Workers >> `"$logs\${Tag}_w$w.log`" 2>> `"$logs\${Tag}_w$w.err`"`""
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine = $cmd; CurrentDirectory = $code}
    "worker $w pid $($r.ProcessId) rc $($r.ReturnValue)"
}
