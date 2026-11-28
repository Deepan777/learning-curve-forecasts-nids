# Launch the Tier-2 analysis workers through WMI; finished scenario x repeat files are skipped (resumable).
param([int]$Workers = 6, [string]$Script = "tier2_worker.py", [string]$Tag = "tier2")
$root = "E:\VIT VELLORE RESEARCH\PAPER 5 --FedAPS-CFO\FedAPS-CFO  Extension Paper 1"
$py = "E:\VIT VELLORE RESEARCH\00_SHARED_ENVIRONMENTS\python_envs\semsafe_iomt_env\Scripts\python.exe"
$code = "$root\04_Code\revision"
$logs = "$root\06_Experiments\revision\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$env = "set OPENBLAS_NUM_THREADS=1&& set OMP_NUM_THREADS=1&& "
for ($w = 0; $w -lt $Workers; $w++) {
    $cmd = "cmd.exe /c `"$env`"$py`" -W ignore `"$code\$Script`" --worker $w --nworkers $Workers >> `"$logs\${Tag}_w$w.log`" 2>> `"$logs\${Tag}_w$w.err`"`""
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine = $cmd; CurrentDirectory = $code}
    "worker $w pid $($r.ProcessId) rc $($r.ReturnValue)"
}
