# Launch the per-flow rerun workers through WMI (not children of the calling session). Finished scenario x repeat
# files are skipped, so the script can be re-run at any time to resume.
param([int]$Workers = 6)
$root = "E:\VIT VELLORE RESEARCH\PAPER 5 --FedAPS-CFO\FedAPS-CFO  Extension Paper 1"
$py = "E:\VIT VELLORE RESEARCH\00_SHARED_ENVIRONMENTS\python_envs\semsafe_iomt_env\Scripts\python.exe"
$code = "$root\04_Code\revision"
$out = "$root\06_Experiments\revision\perflow"
$logs = "$root\06_Experiments\revision\logs"
New-Item -ItemType Directory -Force $out, $logs | Out-Null
$env = "set OPENBLAS_NUM_THREADS=1&& set OMP_NUM_THREADS=1&& "
for ($w = 0; $w -lt $Workers; $w++) {
    $cmd = "cmd.exe /c `"$env`"$py`" -W ignore `"$code\perflow_rerun.py`" --out `"$out`" --worker $w --nworkers $Workers >> `"$logs\perflow_w$w.log`" 2>> `"$logs\perflow_w$w.err`"`""
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine = $cmd; CurrentDirectory = $code}
    "worker $w pid $($r.ProcessId) rc $($r.ReturnValue)"
}
