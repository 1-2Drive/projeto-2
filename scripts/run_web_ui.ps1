#Requires -Version 5.1
<#
Starts the live 3D sandbox: the Python decision server (scripts/serve_sandbox.py) and the
Angular page (web/), and stops the server when the page is stopped with Ctrl+C. The PowerShell
counterpart of scripts/run_web_ui.sh, with the same options and the same steps.

On Windows the easy way is to double-click scripts\run_web_ui.cmd in Explorer: it runs this
file and keeps the window open at the end. From a Command Prompt or a PowerShell window:

  powershell -ExecutionPolicy Bypass -File scripts\run_web_ui.ps1

"-ExecutionPolicy Bypass" applies to this one run only: Windows does not run PowerShell script
files by default, and this avoids changing that setting. With PowerShell 7, on any system:
pwsh scripts/run_web_ui.ps1. Options, after the file name:

  (none)        install what is missing, start both, open the browser
  --check       only say what is installed and what is missing
  --no-open     do not open the browser
  --no-install  stop instead of installing missing packages
  --help

The Python virtual environment is looked for in venv and then in .venv, at the root of the
project. If neither exists, venv is created.

What it installs when missing (once): the Python packages of requirements.txt into the virtual
environment, and the packages of web/package-lock.json into web/node_modules. Both are
downloaded from the internet.

Settings, all optional, as environment variables:
  SERVER_PORT   port of the decision server (default 8770, the one the page expects)
  UI_PORT       port of the page (default 4200)
  SERVER_WAIT   seconds to wait for the server to train its models (default 180)

Written for Windows PowerShell 5.1 (the one every Windows 11 has) and also valid in
PowerShell 7 on Windows, Linux and macOS. Keep it in plain ASCII: Windows PowerShell reads a
file without a byte-order mark in the system's code page, which is why the messages have no
accents.
#>

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

# First of all, go to the root of the project (the folder above this file), wherever the script
# was started from: every relative path below, and the venv that may be created, are relative to it.
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root

function Show-Usage {
    Write-Host 'Arranca o sandbox 3D: o servidor de decisao em Python e a pagina Angular.'
    Write-Host ''
    Write-Host '  Duplo clique em scripts\run_web_ui.cmd, ou numa consola:'
    Write-Host '  powershell -ExecutionPolicy Bypass -File scripts\run_web_ui.ps1 [opcao]'
    Write-Host ''
    Write-Host '  (sem opcao)   instala o que faltar, arranca os dois e abre o browser'
    Write-Host '  --check       so diz o que esta instalado e o que falta'
    Write-Host '  --no-open     nao abre o browser'
    Write-Host '  --no-install  para em vez de instalar os pacotes em falta'
    Write-Host '  --help'
    Write-Host ''
    Write-Host 'Variaveis de ambiente, todas opcionais:'
    Write-Host '  SERVER_PORT   porta do servidor de decisao, por omissao 8770'
    Write-Host '  UI_PORT       porta da pagina, por omissao 4200'
    Write-Host '  SERVER_WAIT   segundos a esperar pelo servidor, por omissao 180'
}

# ----------------------------------------------------------------------------- options and settings
$checkOnly = $false
$openBrowser = $true
$install = $true
foreach ($argument in $args) {
    switch -Regex ([string]$argument) {
        '^--?check$' { $checkOnly = $true; break }
        '^--?no-?open$' { $openBrowser = $false; break }
        '^--?no-?install$' { $install = $false; break }
        '^(--?help|-h|/\?)$' { Show-Usage; exit 0 }
        default { Show-Usage; exit 2 }
    }
}

function Get-Setting([string]$Name, [int]$Default) {
    $value = [Environment]::GetEnvironmentVariable($Name)
    if ([string]::IsNullOrEmpty($value)) { return $Default }
    $number = 0
    if (-not [int]::TryParse($value, [ref]$number)) {
        Write-Host "A variavel $Name tem de ser um numero inteiro: $value"
        exit 2
    }
    return $number
}

$serverPort = Get-Setting 'SERVER_PORT' 8770
$uiPort = Get-Setting 'UI_PORT' 4200
$serverWait = Get-Setting 'SERVER_WAIT' 180
$defaultServerPort = 8770   # DEFAULT_SERVER in web/src/app/sandbox/sandbox.service.ts
$minNode = [version]'20.19' # the Angular packages of the lock file need Node 20.19 or later
$serverUrl = "http://127.0.0.1:$serverPort"

# Windows PowerShell 5.1 only exists on Windows and has no $IsWindows.
$onWindows = $true
if ($PSVersionTable.PSVersion.Major -ge 6) { $onWindows = $IsWindows }


# ----------------------------------------------------------------------------- helpers
# Runs a program with nothing shown and returns its exit code; -1 if it could not be started.
# The error preference is relaxed inside: Windows PowerShell turns a program's redirected error
# output into errors, which would stop the script although the program worked.
function Invoke-Quiet([string]$File, [string[]]$Arguments) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $File @Arguments *> $null
        return $LASTEXITCODE
    }
    catch {
        return -1
    }
    finally {
        $ErrorActionPreference = $previous
    }
}

# Runs a program with its output shown and returns its exit code; -1 if it could not be started.
# The error preference is relaxed here too: where PowerShell itself handles the error output (the
# ISE, a transcript, output piped onwards), a warning from pip or npm must not stop the script.
function Invoke-Shown([string]$File, [string[]]$Arguments) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $File @Arguments | Out-Host
        return $LASTEXITCODE
    }
    catch {
        Write-Host $_.Exception.Message
        return -1
    }
    finally {
        $ErrorActionPreference = $previous
    }
}

# The Python of a virtual environment: Scripts\python.exe on Windows, bin/python elsewhere.
function Get-VenvPython([string]$Directory) {
    if ($onWindows) { return (Join-Path (Join-Path $root $Directory) 'Scripts\python.exe') }
    return (Join-Path (Join-Path $root $Directory) 'bin/python')
}

# What the server answers on /health, or $null if nothing answers. Plain .NET, without a proxy:
# the same in Windows PowerShell and in PowerShell 7, and no progress bar on the console.
function Get-ServerHealth {
    $response = $null
    try {
        $request = [System.Net.WebRequest]::Create("$serverUrl/health")
        $request.Timeout = 2000
        $request.Proxy = $null
        $response = $request.GetResponse()
        $reader = New-Object System.IO.StreamReader($response.GetResponseStream())
        return $reader.ReadToEnd().Trim()
    }
    catch {
        return $null
    }
    finally {
        if ($null -ne $response) { $response.Close() }
    }
}

function Format-YesNo([bool]$Value) {
    if ($Value) { return 'sim' }
    return 'NAO'
}

# ----------------------------------------------------------------------------- what is there
# The virtual environment is venv on some machines and .venv on others. When there is none,
# venv is created further down, with the other installs.
$venvDir = $null
foreach ($candidate in @('venv', '.venv')) {
    if (Test-Path -LiteralPath (Get-VenvPython $candidate)) { $venvDir = $candidate; break }
}
$venvReady = ($null -ne $venvDir)
$python = $null
$pythonReady = $false
if ($venvReady) {
    $python = Get-VenvPython $venvDir
    $pythonReady = ((Invoke-Quiet $python @('-c', 'import fastapi, uvicorn')) -eq 0)
}

# node --version prints, for example, v20.19.2
$nodeVersion = $null
$nodeReady = $false
if (Get-Command node -ErrorAction SilentlyContinue) {
    try { $nodeVersion = [string](& node --version | Select-Object -First 1) } catch { $nodeVersion = $null }
}
if ($nodeVersion -and $nodeVersion -match '^v(\d+)\.(\d+)') {
    $nodeReady = ([version]"$($Matches[1]).$($Matches[2])" -ge $minNode)
}

# On Windows npm is called by its full name: "npm" alone would pick npm.ps1, which the default
# execution policy refuses to run.
$npm = 'npm'
if ($onWindows) {
    $npm = 'npm.cmd'
    # Some version managers install npm as a program, not as a batch file.
    if (-not (Get-Command $npm -ErrorAction SilentlyContinue) -and (Get-Command 'npm.exe' -ErrorAction SilentlyContinue)) { $npm = 'npm.exe' }
}
$npmReady = [bool](Get-Command $npm -ErrorAction SilentlyContinue)
# npm writes node_modules/.package-lock.json at the end of every install. When package-lock.json is
# newer (a pull added or changed packages), the installed packages are out of date.
$webModules = Join-Path $root 'web/node_modules'
$webReady = Test-Path -LiteralPath $webModules -PathType Container
$webState = ''
if ($webReady) {
    $installedLock = Join-Path $webModules '.package-lock.json'
    $projectLock = Join-Path $root 'web/package-lock.json'
    if (-not (Test-Path -LiteralPath $installedLock -PathType Leaf)) {
        $webReady = $false
    } elseif ((Test-Path -LiteralPath $projectLock -PathType Leaf) -and
              ((Get-Item -LiteralPath $projectLock).LastWriteTimeUtc -gt (Get-Item -LiteralPath $installedLock).LastWriteTimeUtc)) {
        $webReady = $false
    }
    if (-not $webReady) { $webState = ' (desatualizados)' }
}

$shownVenv = 'venv ou .venv'
if ($venvReady) { $shownVenv = $venvDir }
$shownNode = 'nenhum'
if ($nodeVersion) { $shownNode = $nodeVersion }
Write-Host ("Ambiente virtual Python: {0}           {1}" -f $shownVenv, (Format-YesNo $venvReady))
Write-Host ("Servidor de decisao: fastapi e uvicorn                 {0}" -f (Format-YesNo $pythonReady))
Write-Host ("Pagina: Node {0} ou posterior (encontrado: {1})   {2}" -f $minNode, $shownNode, (Format-YesNo $nodeReady))
Write-Host ("Pagina: npm                                            {0}" -f (Format-YesNo $npmReady))
Write-Host ("Pagina: pacotes em web/node_modules                    {0}{1}" -f (Format-YesNo $webReady), $webState)

if ($checkOnly) {
    if ($venvReady -and $pythonReady -and $nodeReady -and $npmReady -and $webReady) { exit 0 }
    exit 1
}

if (-not ($nodeReady -and $npmReady)) {
    Write-Host ''
    Write-Host "E preciso o Node $minNode ou posterior, com o npm. Este script nao o instala."
    exit 1
}

# ----------------------------------------------------------------------------- one-time installs
# What creates a virtual environment: the "py" launcher that python.org installs on Windows, or
# plain "python" there; "python3" elsewhere.
$basePython = 'python3'
$basePythonArguments = @()
if ($onWindows) {
    $basePython = 'python'
    if (Get-Command py -ErrorAction SilentlyContinue) { $basePython = 'py'; $basePythonArguments = @('-3') }
}
$basePythonText = (@($basePython) + $basePythonArguments) -join ' '

if (-not ($pythonReady -and $webReady)) {
    if (-not $install) {
        $pipVenv = 'venv'
        if ($venvReady) { $pipVenv = $venvDir }
        Write-Host ''
        Write-Host 'Faltam pacotes e foi pedido --no-install. Para os instalar:'
        if (-not $venvReady) { Write-Host "  $basePythonText -m venv venv" }
        if (-not $pythonReady) { Write-Host "  $(Get-VenvPython $pipVenv) -m pip install -r requirements.txt" }
        if (-not $webReady) { Write-Host '  cd web; npm ci' }
        exit 1
    }
    if (-not $venvReady) {
        Write-Host ''
        Write-Host 'A criar o ambiente virtual em venv ...'
        $venvPath = Join-Path $root 'venv'
        $venvExisted = Test-Path -LiteralPath $venvPath
        $code = Invoke-Shown $basePython ($basePythonArguments + @('-m', 'venv', 'venv'))
        if ($code -ne 0 -or -not (Test-Path -LiteralPath (Get-VenvPython 'venv'))) {
            Write-Host 'Nao foi possivel criar o ambiente virtual. E preciso o Python 3, que este script nao instala.'
            # A half-made venv would be taken for a real one next time. One that was already there is left alone.
            if (-not $venvExisted -and (Test-Path -LiteralPath $venvPath)) { Remove-Item -LiteralPath $venvPath -Recurse -Force }
            exit 1
        }
        $venvDir = 'venv'
        $python = Get-VenvPython $venvDir
    }
    if (-not $pythonReady) {
        Write-Host ''
        Write-Host "A instalar os pacotes Python de requirements.txt em $venvDir ..."
        if ((Invoke-Shown $python @('-m', 'pip', 'install', '-r', 'requirements.txt')) -ne 0) {
            Write-Host ''
            Write-Host 'A instalacao dos pacotes Python falhou. Ver as mensagens acima.'
            exit 1
        }
    }
    if (-not $webReady) {
        # npm ci installs exactly what package-lock.json says and does not change that file.
        Write-Host ''
        Write-Host 'A instalar os pacotes da pagina em web/node_modules (algumas centenas de MB) ...'
        Push-Location -LiteralPath (Join-Path $root 'web')
        try { $code = Invoke-Shown $npm @('ci') } finally { Pop-Location }
        if ($code -ne 0) {
            Write-Host ''
            Write-Host 'A instalacao dos pacotes da pagina falhou. Ver as mensagens acima.'
            exit 1
        }
    }
}

# ----------------------------------------------------------------------------- the server and the page
$server = $null
$runId = [guid]::NewGuid().ToString('N').Substring(0, 8)
$temporary = [IO.Path]::GetTempPath()
$serverLog = Join-Path $temporary "sandbox_server_$runId.log"
$serverErrors = Join-Path $temporary "sandbox_server_$runId.err.log"

function Show-ServerLogs {
    foreach ($file in @($serverLog, $serverErrors)) {
        if (Test-Path -LiteralPath $file) { Get-Content -LiteralPath $file | ForEach-Object { Write-Host "  $_" } }
    }
}

# Stops the server this script started. On Windows the python.exe of a virtual environment can be
# a small launcher with the real interpreter as its child, so the whole process tree is stopped.
function Stop-Server {
    if ($null -eq $server) { return }
    $serverId = $server.Id
    if (-not $server.HasExited) {
        Write-Host ''
        Write-Host 'A parar o servidor de decisao ...'
        if ($onWindows) {
            [void](Invoke-Quiet 'taskkill.exe' @('/F', '/T', '/PID', "$serverId"))
        }
        else {
            try { Stop-Process -Id $serverId -Force -ErrorAction SilentlyContinue } catch { }
        }
        # A process that is being stopped still holds its log files for a moment.
        try { [void]$server.WaitForExit(3000) } catch { }
    }
    foreach ($file in @($serverLog, $serverErrors)) {
        try { Remove-Item -LiteralPath $file -Force -ErrorAction SilentlyContinue } catch { }
    }
}

$exitCode = 0
try {
    # No "exit" inside this block: what has to stop the script sets $ready to false instead, so
    # that the "finally" below is the only way out.
    $ready = $true
    Write-Host ''
    if ($null -ne (Get-ServerHealth)) {
        Write-Host "Ja ha um servidor de decisao a responder em $serverUrl; e esse que a pagina vai usar."
    }
    else {
        Write-Host "A arrancar o servidor de decisao em $serverUrl (treina os modelos primeiro; registo em $serverLog) ..."
        # -NoNewWindow keeps the server attached to this console, so Ctrl+C and closing the window
        # reach it as well. Its output goes to the two log files.
        # It starts in the current folder, which is the root of the project (see the top of the file).
        $server = Start-Process -FilePath $python -ArgumentList @('scripts/serve_sandbox.py', '--port', "$serverPort") `
            -RedirectStandardOutput $serverLog -RedirectStandardError $serverErrors -NoNewWindow -PassThru
        # Holding the handle keeps the process number reserved: Windows reuses numbers, and without
        # this a later "is it still running?" or "stop it" could reach an unrelated program.
        try { $null = $server.Handle } catch { }
        # The wait is measured with a clock: a failed attempt to reach the server can itself take
        # a second or two on Windows, so counting attempts would under-count the time.
        $clock = [System.Diagnostics.Stopwatch]::StartNew()
        $waited = 0
        $announced = 0
        $health = Get-ServerHealth
        while ($ready -and $null -eq $health) {
            if ($server.HasExited) {
                Write-Host 'O servidor de decisao terminou antes de responder. O que escreveu:'
                Show-ServerLogs
                $ready = $false
            }
            elseif ($waited -ge $serverWait) {
                Write-Host "O servidor de decisao nao respondeu em $serverWait s (a variavel SERVER_WAIT da-lhe mais tempo). O que escreveu:"
                Show-ServerLogs
                $ready = $false
            }
            else {
                Start-Sleep -Seconds 1
                $waited = [int][Math]::Floor($clock.Elapsed.TotalSeconds)
                if ($waited -ge $announced + 10) {
                    $announced = $waited - ($waited % 10)
                    Write-Host "  ... a espera ha $waited s"
                }
                $health = Get-ServerHealth
            }
        }
        if ($ready) { Write-Host "Servidor pronto ao fim de $([int][Math]::Floor($clock.Elapsed.TotalSeconds)) s: $health" }
    }

    if (-not $ready) {
        $exitCode = 1
    }
    else {
        $pageUrl = "http://localhost:$uiPort/"
        # The page looks for the server on port 8770 unless the address says otherwise.
        if ($serverPort -ne $defaultServerPort) { $pageUrl = "${pageUrl}?server=$serverUrl" }
        # The page is "ng serve" (the "start" script of web/package.json), run with node directly.
        $serve = @('node_modules/@angular/cli/bin/ng.js', 'serve', '--port', "$uiPort")
        if ($openBrowser -and $serverPort -eq $defaultServerPort) { $serve += '--open' }

        Write-Host ''
        Write-Host "A arrancar a pagina. Abrir: $pageUrl"
        Write-Host 'Ctrl+C termina a pagina e o servidor.'
        Write-Host ''
        # NG_CLI_ANALYTICS=false: the Angular tools do not stop to ask about usage statistics on the first run.
        $env:NG_CLI_ANALYTICS = 'false'
        Push-Location -LiteralPath (Join-Path $root 'web')
        $previous = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            & node @serve
            $exitCode = $LASTEXITCODE
        }
        finally {
            $ErrorActionPreference = $previous
            Pop-Location
        }
    }
}
finally {
    # Runs on a normal end, on an error and on Ctrl+C.
    Stop-Server
}
exit $exitCode

