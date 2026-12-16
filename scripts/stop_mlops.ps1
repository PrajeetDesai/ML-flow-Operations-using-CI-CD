<#
.SYNOPSIS
    Stop the MLOps services started by .\scripts\start_mlops.ps1.

.DESCRIPTION
    Stops, in order, the API, the MLflow tracking server and PostgreSQL, but only what
    start_mlops.ps1 started itself (recorded in .run\<name>.json):

      * A process is stopped only if both its process id and its start time match the record, so a
        program that later reused the same id is never touched. Its child processes (the MLflow
        workers, for example) are stopped with it.
      * Services that were already running before start_mlops.ps1 (started by hand, by VS Code or by
        another tool) are left running.
      * PostgreSQL is shut down cleanly (pg_ctl stop -m fast: open transactions are rolled back, data
        is flushed). The API and MLflow keep no unsaved state of their own (MLflow stores everything
        in PostgreSQL and in mlartifacts), so they are stopped at once.

    Safe to run more than once; records of processes that no longer exist are removed.

    Exit codes: 0 everything stopped (or nothing was running), 1 something could not be stopped.

.PARAMETER KeepPostgres
    Leave PostgreSQL running (only the API and MLflow are stopped).

.EXAMPLE
    .\scripts\stop_mlops.ps1
    .\scripts\stop_mlops.ps1 -KeepPostgres
#>
[CmdletBinding()]
param(
    [switch]$KeepPostgres
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version 2.0
. (Join-Path $PSScriptRoot "mlops_services.ps1")

$allStopped = $true
# Each service is stopped on its own, so an unexpected error with one still stops the others.
foreach ($service in @(@{ Name = "api"; Label = "API" }, @{ Name = "mlflow"; Label = "MLflow tracking server" })) {
    Write-Step $service.Label
    try {
        $record = Read-ServiceRecord $service.Name
        if ($null -eq $record) {
            Write-Note "not started by start_mlops.ps1: nothing to stop"
            continue
        }
        if (-not (Stop-RecordedService $service.Name $record)) { $allStopped = $false }
    }
    catch {
        Write-Host "    Error: $($_.Exception.Message)" -ForegroundColor Red
        $allStopped = $false
    }
}

Write-Step "PostgreSQL"
try {
    $postgres = Read-ServiceRecord "postgres"
    if ($KeepPostgres) {
        Write-Note "left running (-KeepPostgres)"
    }
    elseif ($null -eq $postgres) {
        Write-Note "not started by start_mlops.ps1: left running (stop it with .\scripts\local_postgres.ps1 stop)"
    }
    else {
        & (Join-Path $PSScriptRoot "local_postgres.ps1") stop | Out-Host
        Remove-ServiceRecord "postgres"
        Write-Ok "stopped"
    }
}
catch {
    Write-Host "    Error: $($_.Exception.Message)" -ForegroundColor Red
    $allStopped = $false
}

Write-Host ""
if ($allStopped) {
    Write-Host "Stopped. Start again with .\scripts\start_mlops.ps1" -ForegroundColor Green
    exit 0
}
Write-Host "Some services could not be stopped (see above)." -ForegroundColor Yellow
exit 1
