<#
.SYNOPSIS
    Serve the Plot Digitizer web app locally. No installation required.

.DESCRIPTION
    A minimal static file server built on System.Net.HttpListener, which ships
    with Windows PowerShell. This exists so the app can be handed to someone who
    has nothing installed: the digitizer's Python runs *inside the browser* via
    Pyodide (WebAssembly), so the only thing a local machine has to do is serve
    a folder of files over HTTP.

    It does one thing besides serving files: it lends the page a Windows file
    dialog, so that Save writes back to the project's own file in a browser
    with no save dialog of its own (Firefox, Safari). The page never names a
    path; it asks for a dialog, gets a token, and writes through the token, so
    the only files it can reach are the ones chosen in a dialog on this machine
    during this run. See tools/file_dialog.ps1.

    A plain file:// open will not work: the app uses ES modules and a Web
    Worker, and browsers refuse to load either from the filesystem.

    It runs with no window of its own and stops by itself when the browser tab
    it was opened for goes away, so there is nothing to close by hand. The page
    pings /__alive every few seconds and sends /__bye when it is closed; see
    "Lifetime" below.

    Python is optional here. If a working interpreter is found, the Python
    payload (web/py/plot_digitizer.zip) is rebuilt when the sources are newer;
    otherwise the prebuilt copy shipped alongside is used as is.

.PARAMETER Port
    Preferred port. If busy, the next free port is used automatically, unless
    the busy one is another copy of this server, in which case the browser is
    pointed at that one instead of starting a second.

.PARAMETER NoBrowser
    Do not open a browser window.

.PARAMETER Managed
    Never stop on my own: something else owns this server's lifetime. Used by
    the automated tests, which start it, drive several browsers through it, and
    stop it themselves.

.PARAMETER IdleMinutes
    Stop after this long with no request at all. The page pings while it is
    open, so this only expires once nothing is using the server.

.PARAMETER NoDialogs
    Do not offer the page a file dialog. Save and Open then download and
    upload, as they do on a hosted copy. Implied by -Managed: there is nobody
    at the desktop to answer a dialog, and a modal window would hang the
    harness driving the browser.
#>
[CmdletBinding()]
param(
    [int]$Port = 8000,
    [switch]$NoBrowser,
    [switch]$Managed,
    [switch]$NoDialogs,
    [int]$IdleMinutes = 15
)

$ErrorActionPreference = 'Stop'

# tools/ -> repo root -> web/
$Root = Split-Path -Parent $PSScriptRoot
$WebDir = Join-Path $Root 'web'
$Bundle = Join-Path $WebDir 'py\plot_digitizer.zip'

# Every request within this many seconds of a /__bye cancels the shutdown, so a
# page reload (which also says goodbye) does not take the server with it.
$ByeGraceSeconds = 8
# If no browser ever arrives, it failed to open, or was closed before the page
# loaded, do not leave an invisible process behind for the full idle timeout.
$FirstContactSeconds = 120

# There is no console to read an error off, so anything fatal is also shown in a
# message box. Written to the console as well, for a run started from one.
#
# Only when a browser was asked for, which is exactly the double-click case: a
# modal box would otherwise hang the automated callers, all of which pass
# -NoBrowser and read the text off the console instead.
function Show-Problem {
    param([string[]]$Lines)

    $text = $Lines -join [Environment]::NewLine
    Write-Host ''
    Write-Host $text -ForegroundColor Red
    Write-Host ''
    if ($NoBrowser) { return }
    try {
        Add-Type -AssemblyName System.Windows.Forms
        [void][System.Windows.Forms.MessageBox]::Show(
            $text, 'Plot Digitizer', 'OK', 'Error')
    } catch {
        # No Windows Forms (Server Core, a constrained runspace): the console
        # copy above is then all there is, which is better than failing here.
    }
}

if (-not (Test-Path $WebDir)) {
    Show-Problem @(
        "The app's 'web' folder is missing.",
        '',
        "Expected it at: $WebDir",
        '',
        'Unpack the whole folder and keep it together: the app is the folder,',
        'not a single file.')
    exit 1
}

# --------------------------------------------------------------- Python (optional)

function Find-Python {
    # Never trust a path merely because it exists: a copied .venv points at a
    # base interpreter that is absent on another machine, and bare `python` on
    # Windows is usually Microsoft's App Execution Alias stub. Both LOOK fine
    # and fail on use, so each candidate is actually executed.
    $candidates = @(
        @{ Exe = (Join-Path $Root '.venv\Scripts\python.exe'); Args = @() },
        @{ Exe = 'py';      Args = @('-3') },
        @{ Exe = 'python';  Args = @() },
        @{ Exe = 'python3'; Args = @() }
    )
    foreach ($c in $candidates) {
        try {
            $probeArgs = @($c.Args) + @('-c', 'import sys; print(sys.version_info[0])')
            $out = & $c.Exe @probeArgs 2>$null
            if ($LASTEXITCODE -eq 0 -and $out -match '^3') { return $c }
        } catch {
            # not installed, not on PATH, or a broken shim, try the next one
        }
    }
    return $null
}

function Update-Bundle {
    param($Py)

    $builder = Join-Path $PSScriptRoot 'build_web.py'
    if (-not (Test-Path $builder)) { return }

    $needsBuild = -not (Test-Path $Bundle)
    if (-not $needsBuild) {
        $bundleTime = (Get-Item $Bundle).LastWriteTimeUtc
        $pkg = Join-Path $Root 'plot_digitizer'
        if (Test-Path $pkg) {
            $newest = Get-ChildItem $pkg -Filter *.py |
                Sort-Object LastWriteTimeUtc -Descending |
                Select-Object -First 1
            if ($newest -and $newest.LastWriteTimeUtc -gt $bundleTime) { $needsBuild = $true }
        }
    }
    if (-not $needsBuild) { return }

    if ($null -eq $Py) {
        if (Test-Path $Bundle) {
            Write-Host "  (Python sources changed but no interpreter found - using the bundled payload.)" -ForegroundColor DarkYellow
        }
        return
    }
    Write-Host '  Rebuilding the Python payload...' -ForegroundColor DarkGray
    $buildArgs = @($Py.Args) + @($builder)
    & $Py.Exe @buildArgs | Out-Null
}

# The builder is what an interpreter would be for, and a folder handed to
# someone else does not carry it. Probing there would run up to four processes
# to learn nothing, on the very machines that have no Python to find.
$py = if (Test-Path (Join-Path $PSScriptRoot 'build_web.py')) { Find-Python } else { $null }
Update-Bundle -Py $py

if (-not (Test-Path $Bundle)) {
    Show-Problem @(
        "The Python payload web\py\plot_digitizer.zip is missing, and no Python",
        'interpreter was found to rebuild it.',
        '',
        'If you received this folder from someone else, ask them to run',
        '"python tools\build_web.py" once and re-send it - the file is small.')
    exit 1
}

# ------------------------------------------------------------------ MIME types

# Correct types matter here: a browser refuses an ES module served as anything
# other than JavaScript, and .wasm must be application/wasm for Pyodide to use
# streaming compilation.
$Mime = @{
    '.html' = 'text/html; charset=utf-8'
    '.htm'  = 'text/html; charset=utf-8'
    '.js'   = 'text/javascript; charset=utf-8'
    '.mjs'  = 'text/javascript; charset=utf-8'
    '.css'  = 'text/css; charset=utf-8'
    '.json' = 'application/json; charset=utf-8'
    '.wasm' = 'application/wasm'
    '.zip'  = 'application/zip'
    '.whl'  = 'application/zip'
    '.png'  = 'image/png'
    '.jpg'  = 'image/jpeg'
    '.jpeg' = 'image/jpeg'
    '.gif'  = 'image/gif'
    '.svg'  = 'image/svg+xml'
    '.ico'  = 'image/x-icon'
    '.txt'  = 'text/plain; charset=utf-8'
    '.map'  = 'application/json; charset=utf-8'
    '.data' = 'application/octet-stream'
}

# --------------------------------------------------------------------- listener

# Sent on every reply, so a port that refuses to bind can be identified as
# another copy of this app rather than as something else that likes port 8000.
$ServerTag = 'Plot-Digitizer'

function Test-OurServer {
    param([int]$CandidatePort)

    try {
        $req = [System.Net.WebRequest]::Create("http://localhost:$CandidatePort/__alive")
        $req.Timeout = 1500
        $req.Method = 'GET'
        $resp = $req.GetResponse()
        try {
            return ($resp.Headers['X-Plot-Digitizer'] -eq $ServerTag)
        } finally {
            $resp.Close()
        }
    } catch {
        return $false
    }
}

function Start-Listener {
    param([int]$First, [int]$Span, [bool]$MayReuse)

    for ($p = $First; $p -lt ($First + $Span); $p++) {
        $listener = New-Object System.Net.HttpListener
        # "localhost" (not "+" or "*") is the prefix a standard user is allowed
        # to register without an admin-only netsh urlacl reservation.
        $listener.Prefixes.Add("http://localhost:$p/")
        try {
            $listener.Start()
            return @{ Listener = $listener; Port = $p }
        } catch {
            $listener.Close()
            # Double-clicking twice should show the app twice, not start a
            # second hidden server nobody knows about.
            if ($MayReuse -and (Test-OurServer -CandidatePort $p)) {
                return @{ Listener = $null; Port = $p }
            }
        }
    }
    return $null
}

# A port asked for by name is taken literally, and a harness that owns this
# server's lifetime gets no substitutes: moving to the next free port, or
# adopting whatever is already on that one, would leave it driving a server it
# did not start. Left to itself, scanning is the right behavior, another copy
# of the app, or anything else that likes port 8000, is ordinary.
$span = if ($Managed) { 1 } else { 40 }
$started = Start-Listener -First $Port -Span $span -MayReuse (-not $Managed)
if ($null -eq $started) {
    $where = if ($span -eq 1) { "Port $Port is already in use." }
             else { "No free port was available in the range $Port..$($Port + 39)." }
    Show-Problem @(
        $where,
        '',
        'Close whatever is using it, or start this with another port:',
        '  PlotDigitizer.cmd -Port 9000')
    exit 1
}
$url = "http://localhost:$($started.Port)/"

if ($null -eq $started.Listener) {
    # Already running: show that one instead of starting another.
    if (-not $NoBrowser) { Start-Process $url | Out-Null }
    exit 0
}
$listener = $started.Listener

# ------------------------------------------------------------------ the workers

# Shared across the accept loops, which is what makes the lifetime rules below
# work: every request stamps LastSeen, and /__bye arms the shutdown.
$state = [hashtable]::Synchronized(@{
    LastSeen = [DateTime]::UtcNow
    Requests = 0
    ByeAt    = $null
})

# One request at a time is not enough, and the failure is a hang rather than a
# slowdown. Pyodide asks for pyodide.asm.wasm (about 10 MB) and pyodide.asm.mjs
# at the same time and does not start reading the wasm body until the .mjs has
# arrived. A single-threaded server blocks inside the wasm write as soon as the
# browser's receive buffer fills, so the .mjs it is waiting for never leaves the
# queue: neither side can move, and the app sits on "starting..." for good.
# Several accept loops share the listener, which is thread-safe, so a stalled
# response can never block an unrelated one. Browsers cap themselves at six
# connections per host.
$WorkerCount = 8

$serveLoop = {
    param($listener, $webFull, $mime, $state, $tag, $dialogs)

    # Reply with one JSON object. Used by the endpoints the app's Save and Open
    # talk to; everything else here answers with a file.
    function Write-Json {
        param($Response, $Payload, [int]$Status = 200)

        $json = $Payload | ConvertTo-Json -Compress
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($json)
        $Response.StatusCode = $Status
        $Response.ContentType = 'application/json; charset=utf-8'
        $Response.Headers.Add('Cache-Control', 'no-store')
        $Response.ContentLength64 = $bytes.Length
        $Response.OutputStream.Write($bytes, 0, $bytes.Length)
    }

    # One file dialog, in its own STA process. Returns the chosen path, or ''.
    function Show-Dialog {
        param($Dialogs, [string]$Mode, [string]$Kind, [string]$Suggested)

        $filters = @{
            project = 'Plot Digitizer project (*.pdig.json;*.json;*.pdig)|*.pdig.json;*.json;*.pdig|All files (*.*)|*.*'
            csv     = 'Delimited text (*.csv;*.txt)|*.csv;*.txt|All files (*.*)|*.*'
            xlsx    = 'Excel workbook (*.xlsx)|*.xlsx|All files (*.*)|*.*'
        }
        $filter = $filters[$Kind]
        if (-not $filter) { $filter = $filters['project'] }
        $title = if ($Mode -eq 'open') { 'Open a Plot Digitizer project' }
                 elseif ($Kind -eq 'project') { 'Save as' }
                 else { 'Export points' }

        $argv = @('-NoProfile', '-STA', '-ExecutionPolicy', 'Bypass', '-File', $Dialogs.Script,
                  '-Mode', $Mode, '-Filter', $filter, '-Title', $title)
        # Only the arguments that have something in them. PowerShell drops an
        # empty string on its way to an executable, which leaves the next flag
        # reading as this one's argument and the dialog refusing to open at all,
        # on the first save of a session and on every open.
        if ($Suggested) { $argv += @('-Suggested', $Suggested) }
        if ($Dialogs.LastDir) { $argv += @('-Directory', [string]$Dialogs.LastDir) }
        $out = & $Dialogs.Exe @argv
        $path = ($out | Select-Object -Last 1)
        if ($path) {
            $path = $path.Trim()
            $Dialogs.LastDir = Split-Path -Parent $path
        }
        return $path
    }

    while ($listener.IsListening) {
        try {
            $context = $listener.GetContext()
        } catch {
            break   # the listener was stopped; this thread is done
        }
        $request = $context.Request
        $response = $context.Response
        try {
            $response.Headers.Add('X-Plot-Digitizer', $tag)
            $rel = [System.Uri]::UnescapeDataString($request.Url.AbsolutePath).TrimStart('/')

            # The two lifetime endpoints, before anything touches the disk.
            if ($rel -eq '__bye') {
                # The page is going away. Not acted on immediately: a reload
                # says goodbye too, and its next request cancels this.
                $state.ByeAt = [DateTime]::UtcNow
                $response.StatusCode = 204
                continue
            }
            $state.LastSeen = [DateTime]::UtcNow
            $state.ByeAt = $null
            $state.Requests = $state.Requests + 1
            if ($rel -eq '__alive') {
                $response.StatusCode = 204
                continue
            }

            # What the page asks at startup to find out whether saving to a
            # real file is on offer here.
            if ($rel -eq '__local') {
                Write-Json -Response $response -Payload @{ dialogs = [bool]$dialogs.Enabled }
                continue
            }

            if ($rel -eq '__pick' -or $rel -eq '__write') {
                if (-not $dialogs.Enabled) {
                    Write-Json -Response $response -Status 503 `
                        -Payload @{ error = 'This server cannot open file dialogs.' }
                    continue
                }
                $reader = New-Object System.IO.StreamReader($request.InputStream, [System.Text.Encoding]::UTF8)
                $body = $reader.ReadToEnd() | ConvertFrom-Json
                if ($rel -eq '__pick') {
                    $mode = if ($body.mode -eq 'open') { 'open' } else { 'save' }
                    $path = Show-Dialog -Dialogs $dialogs -Mode $mode -Kind ([string]$body.kind) `
                        -Suggested ([string]$body.suggested)
                    if (-not $path) {
                        Write-Json -Response $response -Payload @{ canceled = $true }
                        continue
                    }
                    $token = [guid]::NewGuid().ToString('N')
                    $dialogs.Targets[$token] = $path
                    $answer = @{ token = $token; path = $path; name = (Split-Path -Leaf $path) }
                    if ($mode -eq 'open') {
                        $answer['data'] = [Convert]::ToBase64String([System.IO.File]::ReadAllBytes($path))
                    }
                    Write-Json -Response $response -Payload $answer
                    continue
                }

                $target = $dialogs.Targets[[string]$body.token]
                if (-not $target) {
                    # Every writable path comes from a dialog, so a token that
                    # is not one names a file nobody chose.
                    Write-Json -Response $response -Status 403 `
                        -Payload @{ error = 'That file was not chosen in a dialog.' }
                    continue
                }
                # Written beside the target and moved into place: a project is
                # often the only copy of an afternoon's work, and a half-written
                # file would replace it.
                $bytes = [Convert]::FromBase64String([string]$body.data)
                $part = "$target.part"
                [System.IO.File]::WriteAllBytes($part, $bytes)
                [System.IO.File]::Copy($part, $target, $true)
                Remove-Item -LiteralPath $part -Force
                Write-Json -Response $response `
                    -Payload @{ ok = $true; path = $target; name = (Split-Path -Leaf $target) }
                continue
            }

            if ([string]::IsNullOrWhiteSpace($rel)) { $rel = 'index.html' }
            $rel = $rel -replace '/', '\'

            $target = Join-Path $webFull $rel
            # Resolve before serving: without this, a crafted "../" path would
            # escape the web folder and expose the rest of the disk.
            $full = [System.IO.Path]::GetFullPath($target)
            if (-not $full.StartsWith($webFull, [StringComparison]::OrdinalIgnoreCase)) {
                $response.StatusCode = 403
            } elseif (Test-Path -LiteralPath $full -PathType Container) {
                $index = Join-Path $full 'index.html'
                if (Test-Path -LiteralPath $index) { $full = $index }
            }

            if ($response.StatusCode -ne 403 -and (Test-Path -LiteralPath $full -PathType Leaf)) {
                $ext = [System.IO.Path]::GetExtension($full).ToLowerInvariant()
                $type = $mime[$ext]
                if (-not $type) { $type = 'application/octet-stream' }
                $bytes = [System.IO.File]::ReadAllBytes($full)
                $response.ContentType = $type
                # No caching: a stale worker or module surviving an edit is a
                # confusing failure mode, and everything here is local anyway.
                $response.Headers.Add('Cache-Control', 'no-store')
                $response.ContentLength64 = $bytes.Length
                $response.OutputStream.Write($bytes, 0, $bytes.Length)
            } elseif ($response.StatusCode -ne 403) {
                $response.StatusCode = 404
                $msg = [System.Text.Encoding]::UTF8.GetBytes("404 Not Found: $rel")
                $response.ContentType = 'text/plain; charset=utf-8'
                $response.ContentLength64 = $msg.Length
                $response.OutputStream.Write($msg, 0, $msg.Length)
            }
        } catch {
            # A bad request, or a browser that hung up mid-download, must never
            # take a worker down with it.
            try { $response.StatusCode = 500 } catch { }
        } finally {
            try { $response.OutputStream.Close() } catch { }
        }
    }
}

# With a trailing separator, so the containment test in the worker cannot be
# satisfied by a sibling folder that merely starts with the same name.
$webFull = (Resolve-Path $WebDir).Path.TrimEnd('\') + '\'

# The file dialog the page borrows for Save and Open, and the paths it has
# handed out. Whether one can be shown at all is settled here, by opening
# nothing, rather than discovered when somebody presses Save.
$dialogScript = Join-Path $PSScriptRoot 'file_dialog.ps1'
$psExe = ''
try { $psExe = [System.Diagnostics.Process]::GetCurrentProcess().Path } catch { }
if (-not $psExe) {
    $psExe = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
}
$dialogsEnabled = (-not $Managed) -and (-not $NoDialogs) -and (Test-Path $dialogScript)
if ($dialogsEnabled) {
    try {
        & $psExe -NoProfile -STA -ExecutionPolicy Bypass -File $dialogScript -Mode probe | Out-Null
        $dialogsEnabled = ($LASTEXITCODE -eq 0)
    } catch {
        $dialogsEnabled = $false
    }
}
$dialogs = [hashtable]::Synchronized(@{
    Enabled = $dialogsEnabled
    Script  = $dialogScript
    Exe     = $psExe
    Targets = [hashtable]::Synchronized(@{})
    LastDir = ''
})

$pool = [runspacefactory]::CreateRunspacePool(1, $WorkerCount)
$pool.Open()
$workers = @()
for ($i = 0; $i -lt $WorkerCount; $i++) {
    $ps = [powershell]::Create()
    $ps.RunspacePool = $pool
    [void]$ps.AddScript($serveLoop).AddArgument($listener).AddArgument($webFull).
        AddArgument($Mime).AddArgument($state).AddArgument($ServerTag).AddArgument($dialogs)
    $workers += @{ Shell = $ps; Handle = $ps.BeginInvoke() }
}

Write-Host ''
Write-Host '  Plot Digitizer' -ForegroundColor Cyan
Write-Host '  --------------'
if ($py) {
    Write-Host "  Python (local, optional): $($py.Exe) $($py.Args -join ' ')" -ForegroundColor DarkGray
} else {
    Write-Host '  No local Python needed - the digitizer runs inside your browser.' -ForegroundColor DarkGray
}
Write-Host "  Serving: $WebDir"
Write-Host "  Address: $url" -ForegroundColor Green
Write-Host ''

if (-not $NoBrowser) { Start-Process $url | Out-Null }

# ------------------------------------------------------------------- lifetime

# Serving happens on the worker runspaces, so this thread only has to decide
# when to stop. Three rules, all driven by what the page itself reports:
#
#   * it said goodbye (closed tab) and nothing has asked for anything since;
#   * nothing has asked for anything for IdleMinutes, which the page's own
#     ping prevents for as long as it is open;
#   * no browser ever arrived, so there is nothing to wait for.
#
# Ctrl+C still works for a run started from a console. It is read as an ordinary
# keypress rather than left to raise a signal so the shutdown below is reached in
# an orderly fashion and the process exits with code 0. A console that cannot be
# put in that mode (a redirected or hidden one) keeps the default handling,
# which is why the result is checked rather than assumed.
$readsKeys = $false
try {
    [Console]::TreatControlCAsInput = $true
    $readsKeys = $true
} catch { }

$idleSeconds = [Math]::Max(60, $IdleMinutes * 60)
$startedAt = [DateTime]::UtcNow

try {
    while ($true) {
        if ($readsKeys -and [Console]::KeyAvailable) {
            $key = [Console]::ReadKey($true)
            if ($key.Key -eq 'C' -and ($key.Modifiers -band [ConsoleModifiers]::Control)) { break }
        }
        if (-not $Managed) {
            $now = [DateTime]::UtcNow
            $bye = $state.ByeAt
            if ($state.Requests -eq 0) {
                if (($now - $startedAt).TotalSeconds -ge $FirstContactSeconds) { break }
            } elseif ($null -ne $bye -and ($now - $bye).TotalSeconds -ge $ByeGraceSeconds) {
                break
            } elseif (($now - $state.LastSeen).TotalSeconds -ge $idleSeconds) {
                break
            }
        }
        Start-Sleep -Milliseconds 250
    }
} finally {
    if ($readsKeys) { try { [Console]::TreatControlCAsInput = $false } catch { } }
    Write-Host '  Stopping.' -ForegroundColor DarkGray
    # Stopping the listener is what wakes every worker out of GetContext().
    try { $listener.Stop() } catch { }
    try { $listener.Close() } catch { }
    foreach ($w in $workers) {
        try { $w.Shell.Stop() } catch { }
        try { $w.Shell.Dispose() } catch { }
    }
    try { $pool.Close(); $pool.Dispose() } catch { }
}
