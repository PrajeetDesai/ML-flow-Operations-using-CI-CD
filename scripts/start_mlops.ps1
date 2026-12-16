<#
.SYNOPSIS
    Start the MLOps services on this machine without Docker: PostgreSQL, the MLflow tracking server
    and the FastAPI prediction service.

.DESCRIPTION
    Uses the project's virtual environment (.venv) and the settings in .env / configs\config.yaml.
    For each service, in order:

      1. PostgreSQL  If it already accepts connections it is used as it is. Otherwise the portable
                     server from .\scripts\local_postgres.ps1 is started (set it up once with
                     .\scripts\local_postgres.ps1 setup).
      2. MLflow      Started only if it is not running yet; waits until /health answers.
      3. API         Started only if it is not running yet; waits until /health answers. The API loads
                     the champion model while it starts.

    Nothing is started twice: a service started earlier by this script (.run\<name>.json) is reused,
    and a port already in use by another program is reported, never taken over or stopped.
    Each service writes its own logs to logs\services\<name>.out.log and <name>.err.log (the previous
    run's logs are kept as *.previous.log). If a service fails to start, its log is shown and the
    processes started for it are stopped again.

    Stop everything with .\scripts\stop_mlops.ps1.

    Exit codes: 0 all services healthy, 1 a service could not be started,
                2 the API is running but has no model loaded (see /health for the reason).

.PARAMETER SkipApi
    Start only PostgreSQL and MLflow (enough for training and the registry commands).

.PARAMETER TimeoutSeconds
    How long to wait for each service to become healthy (default 180).

.EXAMPLE
    .\scripts\start_mlops.ps1
    .\scripts\start_mlops.ps1 -SkipApi
#>
[CmdletBinding()]
param(
    [switch]$SkipApi,
    [ValidateRange(10, 1800)]
    [int]$TimeoutSeconds = 180
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version 2.0
. (Join-Path $PSScriptRoot "mlops_services.ps1")

# Variables the services get (restored in this session afterwards).
$ChildEnvironment = @{
    PYTHONUTF8                = "1"   # UTF-8 console output: no crashes on non-ASCII log lines
    PYTHONUNBUFFERED          = "1"   # log lines reach the log files immediately
    MLFLOW_DISABLE_AGENT_HINT = "1"
}

function Get-Settings {
    if (-not (Test-Path $Python)) {
        throw "Virtual environment not found ($Python). Create it first: see README.md, Installation."
    }
    if (-not (Test-Path (Join-Path $ProjectRoot ".env"))) {
        throw ".env not found. Create it: Copy-Item .env.example .env, then set POSTGRES_PASSWORD."
    }
    Push-Location $ProjectRoot
    try { $result = Invoke-NativeCommand $Python @((Join-Path $PSScriptRoot "service_settings.py")) }
    finally { Pop-Location }
    if ($result.ExitCode -ne 0) {
        throw "Configuration problem (fix .env or configs\config.yaml):`n$($result.Error)"
    }
    return (($result.Output -join "`n") | ConvertFrom-Json)
}

function Move-PreviousLog([string]$Path) {
    if (-not (Test-Path $Path)) { return $Path }
    $previous = $Path -replace '\.log$', '.previous.log'
    try {
        Move-Item -Force -Path $Path -Destination $previous
        return $Path
    }
    catch {
        # Still open (e.g. by a process that is shutting down): write to a new file instead
        return ($Path -replace '\.log$', ".$(Get-Date -Format yyyyMMdd-HHmmss).log")
    }
}

function Start-ServiceProcess([string]$Name, [string[]]$Arguments) {
    New-Item -ItemType Directory -Force $ServiceLogDir | Out-Null
    $out = Move-PreviousLog (Join-Path $ServiceLogDir "$Name.out.log")
    $err = Move-PreviousLog (Join-Path $ServiceLogDir "$Name.err.log")
    $saved = @{}
    foreach ($key in $ChildEnvironment.Keys) {
        $saved[$key] = [Environment]::GetEnvironmentVariable($key, "Process")
        [Environment]::SetEnvironmentVariable($key, $ChildEnvironment[$key], "Process")
    }
    try {
        # Hidden window of its own, output to the log files, and no handles inherited from this script.
        $process = Start-DetachedProcess $Python $Arguments $out $err
    }
    finally {
        foreach ($key in $saved.Keys) { [Environment]::SetEnvironmentVariable($key, $saved[$key], "Process") }
    }
    return @{ Process = $process; Out = $out; Err = $err }
}

function Wait-Healthy([string]$Url, [System.Diagnostics.Process]$Process, [int[]]$Accept) {
    # 'healthy' (with .Response), 'exited' or 'timeout'
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if ($Process.HasExited) { return @{ Result = "exited"; Response = $null } }
        $response = Get-HttpStatus $Url 5
        if ($response -and ($Accept -contains $response.Status)) { return @{ Result = "healthy"; Response = $response } }
        Start-Sleep -Seconds 1
    }
    return @{ Result = "timeout"; Response = $null }
}

function Start-ManagedService {
    param(
        [string]$Name, [string]$Label, [string[]]$Arguments, [int]$Port, [string]$HealthUrl, [int[]]$Accept
    )
    Write-Step "$Label"

    # 1. Started earlier by this script and still running: reuse it.
    $record = Read-ServiceRecord $Name
    if (Test-RecordAlive $record) {
        $response = Get-HttpStatus $HealthUrl 5
        if ($response -and ($Accept -contains $response.Status)) {
            Write-Ok "already running (PID $($record.pid)), not started again"
            return $response
        }
        Write-Note "running (PID $($record.pid)) but not answering yet; waiting up to $TimeoutSeconds s"
        $process = Get-Process -Id ([int]$record.pid)
        $wait = Wait-Healthy $HealthUrl $process $Accept
        if ($wait.Result -eq "healthy") { Write-Ok "healthy (PID $($record.pid))"; return $wait.Response }
        Show-LogTail @($record.err_log, $record.out_log)
        throw "$Label (PID $($record.pid)) is not healthy. Stop it with .\scripts\stop_mlops.ps1 and start again."
    }
    if ($record) { Remove-ServiceRecord $Name }  # stale: the process is gone

    # 2. Port already taken by a process this script did not start.
    $owner = Get-PortOwner $Port
    if ($owner) {
        $response = Get-HttpStatus $HealthUrl 5
        if ($response -and ($Accept -contains $response.Status)) {
            Write-Ok "already running on port $Port as $(Get-ProcessLabel $owner), started outside this script: using it"
            Write-Note "(stop_mlops.ps1 leaves it running; stop it where it was started)"
            return $response
        }
        throw "Port $Port is in use by $(Get-ProcessLabel $owner), which is not the $Label. " +
            "Stop that program or choose another port in .env. Nothing was stopped."
    }

    # 3. Start it.
    $started = Start-ServiceProcess $Name $Arguments
    $process = $started.Process
    Write-Note "started PID $($process.Id); waiting for $HealthUrl (up to $TimeoutSeconds s)"
    $record = @{
        name = $Name; pid = $process.Id; start_time = (Get-StartTimeText $process); port = $Port
        command = "python $($Arguments -join ' ')"; health_url = $HealthUrl
        out_log = $started.Out; err_log = $started.Err; started_at = (Get-Date).ToUniversalTime().ToString("o")
        descendants = @()
    }
    Save-ServiceRecord $Name $record  # written at once, so stop_mlops.ps1 can stop it even while it starts

    $wait = Wait-Healthy $HealthUrl $process $Accept
    if ($wait.Result -ne "healthy") {
        $reason = if ($wait.Result -eq "exited") { "exited with code $($process.ExitCode)" } else { "did not become healthy within $TimeoutSeconds s" }
        Write-Problem "$Label $reason"
        Show-LogTail @($started.Err, $started.Out)
        $null = Stop-RecordedService $Name (Read-ServiceRecord $Name)
        throw "$Label failed to start ($reason). Full logs: $($started.Err)"
    }
    $record.descendants = @(Get-Descendants $process.Id)
    Save-ServiceRecord $Name $record
    Write-Ok "healthy (PID $($process.Id)); logs: logs\services\$Name.err.log"
    return $wait.Response
}

function Start-Postgres($settings) {
    Write-Step "PostgreSQL ($($settings.postgres_host):$($settings.postgres_port))"
    if (Test-TcpPort $settings.postgres_host $settings.postgres_port) {
        $note = if (Read-ServiceRecord "postgres") { "started earlier by start_mlops.ps1" } else { "started outside this script; stop_mlops.ps1 leaves it running" }
        Write-Ok "already accepting connections ($note)"
        return
    }
    $localInstall = Join-Path $env:LOCALAPPDATA "mlops-postgres\pgsql\bin\postgres.exe"
    if (-not $settings.postgres_local) {
        throw "PostgreSQL at $($settings.postgres_host):$($settings.postgres_port) is not reachable. Start it, or check POSTGRES_HOST/POSTGRES_PORT in .env."
    }
    if (-not (Test-Path $localInstall)) {
        throw "PostgreSQL is not running on port $($settings.postgres_port) and the portable server is not set up. Run once: .\scripts\local_postgres.ps1 setup"
    }
    New-Item -ItemType Directory -Force $ServiceLogDir | Out-Null
    $startLog = Join-Path $ServiceLogDir "postgres.start.log"
    $code = Invoke-DetachedScript (Join-Path $PSScriptRoot "local_postgres.ps1") @("start") $startLog
    Get-Content -Path $startLog -ErrorAction SilentlyContinue | ForEach-Object { Write-Note $_ }
    if ($code -ne 0) { throw "local_postgres.ps1 start failed (exit code $code); see $startLog" }
    if (-not (Test-TcpPort $settings.postgres_host $settings.postgres_port 5000)) {
        throw "PostgreSQL did not start; see $env:LOCALAPPDATA\mlops-postgres\postgres.log"
    }
    Save-ServiceRecord "postgres" @{ name = "postgres"; started_by = "start_mlops.ps1"; port = [int]$settings.postgres_port; started_at = (Get-Date).ToUniversalTime().ToString("o") }
    Write-Ok "started"
}

# ------------------------------------------------------------------------------------------------
$exitCode = 0
try {
    Write-Step "Checking the environment"
    $settings = Get-Settings
    Write-Ok "virtual environment and .env found; settings valid"

    Start-Postgres $settings

    if ($settings.mlflow_local) {
        $null = Start-ManagedService -Name "mlflow" -Label "MLflow tracking server ($($settings.tracking_uri), $($settings.mlflow_workers) workers)" `
            -Arguments @("scripts\start_mlflow_server.py") -Port $settings.mlflow_port -HealthUrl $settings.mlflow_health_url -Accept @(200)
    }
    elseif ($settings.tracking_server) {
        Write-Step "MLflow tracking server ($($settings.tracking_uri), not on this machine)"
        $response = Get-HttpStatus $settings.mlflow_health_url 10
        if (-not $response -or $response.Status -ne 200) { throw "The tracking server at $($settings.tracking_uri) is not reachable." }
        Write-Ok "reachable"
    }

    if (-not $SkipApi) {
        $health = Start-ManagedService -Name "api" -Label "API ($($settings.api_url))" -Arguments @("-m", "api.main") `
            -Port $settings.api_port -HealthUrl "$($settings.api_url)/health" -Accept @(200, 503)
        if ($health.Status -eq 503) {
            $detail = try { ($health.Body | ConvertFrom-Json).detail } catch { $health.Body }
            Write-Problem "the API is running but has no model loaded: $detail"
            Write-Problem "it retries on later requests; logs: logs\services\api.err.log and logs\api.log"
            $exitCode = 2
        }
        else {
            $version = try { ($health.Body | ConvertFrom-Json).model_version } catch { "?" }
            Write-Ok "serving model version $version"
        }
    }

    Write-Host ""
    Write-Host "MLOps services are running:" -ForegroundColor Green
    Write-Host "  MLflow UI    $($settings.tracking_uri)"
    if (-not $SkipApi) { Write-Host "  API docs     $($settings.api_url)/docs" }
    Write-Host "  Logs         logs\services\"
    Write-Host "  Stop         .\scripts\stop_mlops.ps1"
}
catch {
    Write-Host ""
    Write-Host "Error: $($_.Exception.Message)" -ForegroundColor Red
    $exitCode = 1
}
exit $exitCode
