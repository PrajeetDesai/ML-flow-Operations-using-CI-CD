<#
.SYNOPSIS
    Shared functions for start_mlops.ps1 and stop_mlops.ps1 (dot-sourced; not run on its own).

.DESCRIPTION
    Each service started by start_mlops.ps1 gets a record in .run\<name>.json: process id, the
    process's start time, its child processes, port and log files. A process counts as ours only if
    both its id and its start time match the record, so a process that later reuses the same id is
    never touched. Windows PowerShell 5.1 compatible.
#>
[Diagnostics.CodeAnalysis.SuppressMessageAttribute("PSUseDeclaredVarsMoreThanAssignments", "",
    Justification = "The variables are used by the scripts that dot-source this file")]
param()

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$RunDir = Join-Path $ProjectRoot ".run"
$ServiceLogDir = Join-Path $ProjectRoot "logs\services"
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

function Write-Step([string]$Message) { Write-Host "==> $Message" -ForegroundColor Cyan }
function Write-Ok([string]$Message) { Write-Host "    $Message" -ForegroundColor Green }
function Write-Note([string]$Message) { Write-Host "    $Message" }
function Write-Problem([string]$Message) { Write-Host "    $Message" -ForegroundColor Yellow }

function Invoke-NativeCommand([string]$FilePath, [string[]]$ArgumentList = @()) {
    <#
        Runs a native program and returns its exit code, standard output lines and standard error
        text. Windows PowerShell 5.1 turns each line a native program writes to a redirected standard
        error into an error record, and under $ErrorActionPreference = "Stop" the first such line
        aborts the caller before the exit code can be read. So the preference is relaxed here only
        (an assignment in a function is local to it).
    #>
    $ErrorActionPreference = "Continue"
    $lines = @(& $FilePath @ArgumentList 2>&1)
    $code = $LASTEXITCODE
    $errorRecords = @($lines | Where-Object { $_ -is [System.Management.Automation.ErrorRecord] })
    return [pscustomobject]@{
        ExitCode = $code
        Output   = @($lines | Where-Object { $_ -isnot [System.Management.Automation.ErrorRecord] } | ForEach-Object { [string]$_ })
        Error    = (@($errorRecords | ForEach-Object { $_.ToString() }) -join "`n")
    }
}

function Start-DetachedProcess([string]$FilePath, [string[]]$ArgumentList, [string]$Out, [string]$Err) {
    <#
        Starts a long-running program in a hidden window of its own, with its standard output and
        standard error written to $Out and $Err, and returns its process: cmd.exe, which runs the
        program, waits for it and exits with its exit code. It is started through ShellExecute, which
        passes no handles on. With Start-Process the program and its child processes would inherit
        this script's output pipe, and a program reading start_mlops.ps1's output (Python, a CI
        system) would wait until the services stop. The own window keeps it running after this
        console closes.
    #>
    foreach ($part in @($FilePath) + @($ArgumentList) + @($Out, $Err)) {
        if ($part -match '["%]') { throw "Cannot start ${FilePath}: '$part' contains a double quote or a percent sign" }
    }
    $line = (@($FilePath) + @($ArgumentList) | ForEach-Object { '"' + $_ + '"' }) -join " "
    $startInfo = New-Object System.Diagnostics.ProcessStartInfo (Join-Path $env:SystemRoot "System32\cmd.exe")
    $startInfo.Arguments = "/d /s /c `"$line > `"$Out`" 2> `"$Err`"`""  # /s: the outer quotes are removed
    $startInfo.UseShellExecute = $true
    $startInfo.WindowStyle = [System.Diagnostics.ProcessWindowStyle]::Hidden
    $startInfo.WorkingDirectory = $ProjectRoot
    $process = [System.Diagnostics.Process]::Start($startInfo)
    $null = $process.Handle  # keeps the handle, so the exit code is available if it stops early
    return $process
}

function Invoke-DetachedScript([string]$Script, [string[]]$ArgumentList, [string]$Log, [int]$TimeoutSeconds = 120) {
    <#
        Runs a PowerShell script in a hidden window of its own, waits for it and returns its exit code;
        its output goes to $Log. It is started through ShellExecute, which passes no handles on. A
        server the script leaves running (postgres.exe, started through pg_ctl and cmd.exe) would
        otherwise inherit this script's output pipe, and a program reading start_mlops.ps1's output
        (Python, a CI system) would wait until that server stops.
    #>
    $quote = { param([string]$Text) "'" + ($Text -replace "'", "''") + "'" }
    $call = (@(& $quote $Script) + @($ArgumentList | ForEach-Object { & $quote $_ })) -join " "
    $command = "try { & $call *>&1 | Out-File -Encoding utf8 -FilePath $(& $quote $Log); exit 0 } " +
        "catch { `$_ | Out-File -Append -Encoding utf8 -FilePath $(& $quote $Log); exit 1 }"
    $startInfo = New-Object System.Diagnostics.ProcessStartInfo "powershell.exe"
    $startInfo.Arguments = "-NoProfile -NonInteractive -ExecutionPolicy Bypass -Command `"$command`""
    $startInfo.UseShellExecute = $true
    $startInfo.WindowStyle = [System.Diagnostics.ProcessWindowStyle]::Hidden
    $startInfo.WorkingDirectory = $ProjectRoot
    $process = [System.Diagnostics.Process]::Start($startInfo)
    if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
        Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue  # the helper only, not what it started
        throw "$(Split-Path -Leaf $Script) did not finish within $TimeoutSeconds s; see $Log"
    }
    return $process.ExitCode
}

function Get-RecordPath([string]$Name) { Join-Path $RunDir "$Name.json" }

function Read-ServiceRecord([string]$Name) {
    $path = Get-RecordPath $Name
    if (-not (Test-Path $path)) { return $null }
    try { return (Get-Content -Raw -Path $path | ConvertFrom-Json) }
    catch { Write-Problem "Ignoring unreadable $path"; return $null }
}

function Save-ServiceRecord([string]$Name, [hashtable]$Record) {
    New-Item -ItemType Directory -Force $RunDir | Out-Null
    $json = ConvertTo-Json -InputObject $Record -Depth 5
    [System.IO.File]::WriteAllText((Get-RecordPath $Name), $json + "`n", (New-Object System.Text.UTF8Encoding $false))
}

function Remove-ServiceRecord([string]$Name) {
    Remove-Item -Force -ErrorAction SilentlyContinue (Get-RecordPath $Name)
}

function Get-StartTimeText([System.Diagnostics.Process]$Process) {
    return $Process.StartTime.ToUniversalTime().ToString("o")
}

function Test-SameProcess([int]$ProcessId, [string]$StartTime) {
    # True only if a process with this id exists AND started at the recorded time.
    if ($ProcessId -le 0 -or -not $StartTime) { return $false }
    $process = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
    if ($null -eq $process) { return $false }
    try {
        $recorded = [DateTime]::Parse($StartTime, $null, [System.Globalization.DateTimeStyles]::RoundtripKind)
        return ([Math]::Abs(($process.StartTime.ToUniversalTime() - $recorded.ToUniversalTime()).TotalSeconds) -lt 1)
    }
    catch { return $false }
}

function Test-RecordAlive($Record) {
    if ($null -eq $Record) { return $false }
    return (Test-SameProcess ([int]$Record.pid) ([string]$Record.start_time))
}

function Get-Descendants([int]$RootId) {
    # Child processes (recursively) of $RootId that started after it: @(@{pid; start_time}, ...).
    $result = @()
    try { $all = @(Get-CimInstance Win32_Process -ErrorAction Stop | Select-Object ProcessId, ParentProcessId, CreationDate) }
    catch { return $result }
    $root = $all | Where-Object { $_.ProcessId -eq $RootId } | Select-Object -First 1
    if ($null -eq $root) { return $result }
    $queue = New-Object System.Collections.Queue
    $queue.Enqueue($root)
    while ($queue.Count -gt 0) {
        $parent = $queue.Dequeue()
        foreach ($child in $all | Where-Object { $_.ParentProcessId -eq $parent.ProcessId -and $_.ProcessId -ne $parent.ProcessId }) {
            if ($child.CreationDate -lt $parent.CreationDate.AddSeconds(-1)) { continue }  # id reused by an older process
            $result += @{ pid = [int]$child.ProcessId; start_time = $child.CreationDate.ToUniversalTime().ToString("o") }
            $queue.Enqueue($child)
        }
    }
    return $result
}

function Get-PortOwner([int]$Port) {
    # Id of the process listening on TCP $Port, or $null when the port is free.
    if (Get-Command Get-NetTCPConnection -ErrorAction SilentlyContinue) {
        $connection = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($connection) { return [int]$connection.OwningProcess }
        return $null
    }
    foreach ($line in (netstat.exe -ano)) {  # fallback where the NetTCPIP module is missing
        if ($line -match "^\s*TCP\s+\S+:$Port\s+\S+\s+LISTENING\s+(\d+)\s*$") { return [int]$Matches[1] }
    }
    return $null
}

function Get-ProcessLabel([int]$ProcessId) {
    $process = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
    if ($process) { return "PID $ProcessId ($($process.ProcessName))" }
    return "PID $ProcessId"
}

function Get-HttpStatus([string]$Url, [int]$TimeoutSeconds = 5) {
    # @{ Status = <int>; Body = <string> } for any HTTP answer (including 503), $null if nothing answers.
    try {
        $request = [System.Net.HttpWebRequest]::Create($Url)
        $request.Timeout = $TimeoutSeconds * 1000
        $request.ReadWriteTimeout = $TimeoutSeconds * 1000
        $request.Proxy = $null  # local services: never through a proxy
        $response = $request.GetResponse()
    }
    catch [System.Net.WebException] {
        $response = $_.Exception.Response
        if ($null -eq $response) { return $null }
    }
    catch { return $null }
    try {
        $reader = New-Object System.IO.StreamReader($response.GetResponseStream())
        $body = $reader.ReadToEnd()
        $reader.Dispose()
        return @{ Status = [int]$response.StatusCode; Body = $body }
    }
    finally { $response.Close() }
}

function Test-TcpPort([string]$HostName, [int]$Port, [int]$TimeoutMilliseconds = 2000) {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $connect = $client.BeginConnect($HostName, $Port, $null, $null)
        if (-not $connect.AsyncWaitHandle.WaitOne($TimeoutMilliseconds)) { return $false }
        $client.EndConnect($connect)
        return $true
    }
    catch { return $false }
    finally { $client.Close() }
}

function Show-LogTail([string[]]$Paths, [int]$Lines = 25) {
    foreach ($path in $Paths) {
        if ($path -and (Test-Path $path) -and (Get-Item $path).Length -gt 0) {
            Write-Host "    --- last $Lines lines of $path" -ForegroundColor DarkGray
            Get-Content -Path $path -Tail $Lines | ForEach-Object { Write-Host "    $_" -ForegroundColor DarkGray }
        }
    }
}

function Wait-PortReleased([int]$Port, [int]$TimeoutSeconds = 15) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if ($null -eq (Get-PortOwner $Port)) { return $true }
        Start-Sleep -Milliseconds 500
    }
    return ($null -eq (Get-PortOwner $Port))
}

function Stop-RecordedService([string]$Name, $Record) {
    <#
        Stops the process tree in $Record, only processes whose id AND start time match.
        Returns $true when nothing of it is left running and its port is free.
    #>
    $targets = @()
    if (Test-RecordAlive $Record) {
        $targets += @{ pid = [int]$Record.pid; start_time = [string]$Record.start_time }
        $targets += Get-Descendants ([int]$Record.pid)  # children started since the record was written
    }
    if ($Record.PSObject.Properties["descendants"]) {
        foreach ($child in @($Record.descendants)) {
            if ($child -and (Test-SameProcess ([int]$child.pid) ([string]$child.start_time))) {
                $targets += @{ pid = [int]$child.pid; start_time = [string]$child.start_time }
            }
        }
    }
    $unique = @{}
    foreach ($target in $targets) { $unique[[string]$target.pid] = $target }
    $targets = @($unique.Values)
    if ($targets.Count -eq 0) {
        Write-Note "$Name is not running (removing its stale record)"
        Remove-ServiceRecord $Name
        return $true
    }

    $rootId = [int]$Record.pid
    if (Test-RecordAlive $Record) {
        # The whole tree: launcher, server, workers. taskkill reports a member that exited by itself
        # meanwhile (the venv launcher exits as soon as its child is killed) as an error; whether
        # everything stopped is checked below, so its exit code and messages are not needed.
        $null = Invoke-NativeCommand "taskkill.exe" @("/PID", [string]$rootId, "/T", "/F")
    }
    foreach ($target in $targets) {  # anything left, e.g. a worker whose parent already exited
        if (Test-SameProcess $target.pid $target.start_time) {
            Stop-Process -Id $target.pid -Force -ErrorAction SilentlyContinue
        }
    }

    $deadline = (Get-Date).AddSeconds(10)  # killed processes take a moment to disappear
    do {
        $left = @($targets | Where-Object { Test-SameProcess $_.pid $_.start_time })
        if ($left.Count -gt 0) { Start-Sleep -Milliseconds 250 }
    } while ($left.Count -gt 0 -and (Get-Date) -lt $deadline)
    $portFree = $true
    if ($Record.PSObject.Properties["port"] -and $Record.port) {
        $portFree = Wait-PortReleased ([int]$Record.port)
    }
    if ($left.Count -gt 0) {
        Write-Problem "$Name : could not stop $(($left | ForEach-Object { $_.pid }) -join ', ')"
        return $false
    }
    Remove-ServiceRecord $Name
    if (-not $portFree) {
        $owner = Get-PortOwner ([int]$Record.port)
        Write-Problem "$Name stopped, but port $($Record.port) is still in use by $(Get-ProcessLabel $owner) (not started by these scripts; left alone)"
        return $false
    }
    Write-Ok "$Name stopped (PID $rootId and $($targets.Count - 1) child process(es))"
    return $true
}
