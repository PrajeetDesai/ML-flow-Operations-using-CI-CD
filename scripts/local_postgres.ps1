<#
.SYNOPSIS
    Run a portable PostgreSQL 17 server for the MLflow backend store on this machine
    (no Docker, no admin rights, no Windows service).

.DESCRIPTION
    setup   First run: download the official EnterpriseDB Windows binaries, verify their digital
            signature, initialise a database cluster with the credentials from .env, start the
            server on localhost and create the MLflow database. Safe to run again.
    start   Start the server (for example after a reboot).
    stop    Stop the server.
    status  Show whether the server is running and accepting connections.

    Files are kept outside the project, in $env:LOCALAPPDATA\mlops-postgres (change with -InstallRoot):
        pgsql\         PostgreSQL binaries
        data\          database cluster (MLflow metadata)
        postgres.log   server log

    To remove everything: .\scripts\local_postgres.ps1 stop, then delete the InstallRoot folder.

.EXAMPLE
    .\scripts\local_postgres.ps1 setup
    .\scripts\local_postgres.ps1 status
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet("setup", "start", "stop", "status")]
    [string]$Action = "status",

    [string]$InstallRoot = (Join-Path $env:LOCALAPPDATA "mlops-postgres"),

    [string]$Version = "17.12-1"
)

$ErrorActionPreference = "Stop"
$InstallRoot = [System.IO.Path]::GetFullPath($InstallRoot)
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PgHome = Join-Path $InstallRoot "pgsql"
$Bin = Join-Path $PgHome "bin"
$DataDir = Join-Path $InstallRoot "data"
$LogFile = Join-Path $InstallRoot "postgres.log"

function Read-DotEnv {
    $path = Join-Path $ProjectRoot ".env"
    if (-not (Test-Path $path)) {
        throw ".env not found. Create it: Copy-Item .env.example .env, then set POSTGRES_PASSWORD."
    }
    $values = @{}
    foreach ($line in Get-Content $path) {
        if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$') { $values[$Matches[1]] = $Matches[2] }
    }
    foreach ($key in "POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB") {
        if (-not $values[$key]) { throw "$key is not set in .env" }
    }
    if ($values["POSTGRES_PASSWORD"] -eq "change-me") { throw "Set a real POSTGRES_PASSWORD in .env first." }
    foreach ($key in "POSTGRES_USER", "POSTGRES_DB") {
        if ($values[$key] -notmatch '^[A-Za-z_][A-Za-z0-9_]*$') { throw "$key must contain only letters, digits and '_'" }
    }
    if (-not $values["POSTGRES_PORT"]) { $values["POSTGRES_PORT"] = "5432" }
    return $values
}

function Install-Binaries {
    if (Test-Path (Join-Path $Bin "postgres.exe")) {
        Write-Host "Binaries already installed in $PgHome"
        return
    }
    $url = "https://get.enterprisedb.com/postgresql/postgresql-$Version-windows-x64-binaries.zip"
    $downloadDir = Join-Path $InstallRoot "download"
    New-Item -ItemType Directory -Force $downloadDir | Out-Null
    $zip = Join-Path $downloadDir "postgresql-$Version-windows-x64-binaries.zip"

    Write-Host "Downloading $url"
    & curl.exe -fL --retry 3 --silent --show-error -o $zip $url
    if ($LASTEXITCODE -ne 0) { throw "Download failed (curl exit code $LASTEXITCODE)" }

    Write-Host "Extracting bin, lib and share (skipping pgAdmin, StackBuilder, docs and debug symbols)"
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $rootPrefix = $InstallRoot.TrimEnd('\') + '\'
    $archive = [System.IO.Compression.ZipFile]::OpenRead($zip)
    try {
        foreach ($entry in $archive.Entries) {
            $name = $entry.FullName -replace '\\', '/'
            if ($name -notmatch '^pgsql/(bin|lib|share)/' -or $name.EndsWith('/')) { continue }
            $target = [System.IO.Path]::GetFullPath((Join-Path $InstallRoot $name))
            if (-not $target.StartsWith($rootPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
                throw "Refusing to extract an entry outside $InstallRoot : $name"
            }
            New-Item -ItemType Directory -Force (Split-Path -Parent $target) | Out-Null
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $target, $true)
        }
    }
    finally {
        $archive.Dispose()
    }

    $signature = Get-AuthenticodeSignature (Join-Path $Bin "postgres.exe")
    if ($signature.Status -ne "Valid") {
        Remove-Item -Recurse -Force $PgHome
        throw "postgres.exe failed the digital signature check ($($signature.Status)); binaries removed."
    }
    Write-Host "Signature valid: $($signature.SignerCertificate.Subject)"
    Remove-Item -Recurse -Force $downloadDir
}

function Initialize-Cluster($settings) {
    if (Test-Path (Join-Path $DataDir "PG_VERSION")) {
        Write-Host "Database cluster already initialised in $DataDir"
        return
    }
    $passwordFile = Join-Path $InstallRoot "initdb-password.tmp"
    try {
        [System.IO.File]::WriteAllText($passwordFile, $settings["POSTGRES_PASSWORD"])
        & (Join-Path $Bin "initdb.exe") -D $DataDir -U $settings["POSTGRES_USER"] "--pwfile=$passwordFile" `
            -E UTF8 --no-locale --auth=scram-sha-256
        if ($LASTEXITCODE -ne 0) { throw "initdb failed (exit code $LASTEXITCODE)" }
    }
    finally {
        Remove-Item -Force $passwordFile -ErrorAction SilentlyContinue
    }
}

function Test-ServerRunning {
    if (-not (Test-Path (Join-Path $DataDir "PG_VERSION"))) { return $false }
    & (Join-Path $Bin "pg_ctl.exe") status -D $DataDir *> $null
    return ($LASTEXITCODE -eq 0)
}

function Start-Server($settings) {
    if (Test-ServerRunning) {
        Write-Host "PostgreSQL is already running"
        return
    }
    $port = $settings["POSTGRES_PORT"]
    $arguments = "start -D `"$DataDir`" -l `"$LogFile`" -w -t 60 -o `"-p $port -c listen_addresses=localhost`""
    $output = Join-Path $InstallRoot "pg_ctl-output.txt"
    # Start-Process with redirected output keeps the server detached from this console.
    $process = Start-Process -FilePath (Join-Path $Bin "pg_ctl.exe") -ArgumentList $arguments -NoNewWindow `
        -PassThru -RedirectStandardOutput $output -RedirectStandardError "$output.err"
    $null = $process.Handle
    $process.WaitForExit()
    if ($process.ExitCode -ne 0) {
        throw "pg_ctl start failed (exit code $($process.ExitCode)); see $LogFile"
    }
    Write-Host "PostgreSQL started on localhost:$port (log: $LogFile)"
}

function New-MlflowDatabase($settings) {
    $port = $settings["POSTGRES_PORT"]
    $user = $settings["POSTGRES_USER"]
    $database = $settings["POSTGRES_DB"]
    $env:PGPASSWORD = $settings["POSTGRES_PASSWORD"]
    try {
        $exists = & (Join-Path $Bin "psql.exe") -h localhost -p $port -U $user -d postgres -tAc `
            "SELECT 1 FROM pg_database WHERE datname = '$database'"
        if ($LASTEXITCODE -ne 0) { throw "Could not connect to PostgreSQL as $user" }
        if ("$exists".Trim() -eq "1") {
            Write-Host "Database '$database' already exists"
        }
        else {
            & (Join-Path $Bin "createdb.exe") -h localhost -p $port -U $user $database
            if ($LASTEXITCODE -ne 0) { throw "createdb failed (exit code $LASTEXITCODE)" }
            Write-Host "Database '$database' created (owner: $user)"
        }
    }
    finally {
        Remove-Item Env:PGPASSWORD -ErrorAction SilentlyContinue
    }
}

function Show-Status($settings) {
    if (-not (Test-Path (Join-Path $Bin "postgres.exe"))) {
        Write-Host "Not installed. Run: .\scripts\local_postgres.ps1 setup"
        return
    }
    $port = $settings["POSTGRES_PORT"]
    $ready = & (Join-Path $Bin "pg_isready.exe") -h localhost -p $port
    Write-Host "Install root: $InstallRoot"
    Write-Host "Server:       $(if (Test-ServerRunning) { 'running' } else { 'stopped' })"
    Write-Host "pg_isready:   $ready"
}

$settings = Read-DotEnv
switch ($Action) {
    "setup" {
        New-Item -ItemType Directory -Force $InstallRoot | Out-Null
        Install-Binaries
        Initialize-Cluster $settings
        Start-Server $settings
        New-MlflowDatabase $settings
        Show-Status $settings
    }
    "start" { Start-Server $settings; Show-Status $settings }
    "stop" {
        if (Test-ServerRunning) {
            & (Join-Path $Bin "pg_ctl.exe") stop -D $DataDir -m fast -w
            if ($LASTEXITCODE -ne 0) { throw "pg_ctl stop failed (exit code $LASTEXITCODE)" }
        }
        else {
            Write-Host "PostgreSQL is not running"
        }
    }
    "status" { Show-Status $settings }
}
