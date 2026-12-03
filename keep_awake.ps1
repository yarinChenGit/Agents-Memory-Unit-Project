# Keeps Windows awake (no idle sleep / Modern Standby, display stays on) while this window runs.
# Start:  powershell -ExecutionPolicy Bypass -File keep_awake.ps1     Stop: Ctrl+C or close the window.
Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
# ES_CONTINUOUS 0x80000000 | ES_SYSTEM_REQUIRED 0x1 | ES_DISPLAY_REQUIRED 0x2
$flags = [uint32]2147483651
Write-Host "keeping the computer awake; close this window (or Ctrl+C) to stop"
while ($true) {
    [Win32.Power]::SetThreadExecutionState($flags) | Out-Null
    Start-Sleep -Seconds 30
}
