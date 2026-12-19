<#
.SYNOPSIS
    Show one Windows file dialog and print the path that was chosen.

.DESCRIPTION
    Called by tools/serve.ps1, which lends the dialog to the app so that Save
    can write back to the file a project came from in a browser that has no
    save dialog of its own (Firefox, Safari).

    It is a separate process because a common dialog needs a single-threaded
    apartment, and the server answers requests on a pool of runspaces, which
    are not. Run it with -STA.

    Prints the chosen path, and nothing at all when the dialog is canceled.

.PARAMETER Mode
    open, save, or probe. probe opens nothing: it answers whether a dialog
    could be shown on this machine at all.
#>
[CmdletBinding()]
param(
    [ValidateSet('open', 'save', 'probe')][string]$Mode = 'save',
    [string]$Filter = 'All files (*.*)|*.*',
    [string]$Suggested = '',
    [string]$Directory = '',
    [string]$Title = 'Save'
)

$ErrorActionPreference = 'Stop'

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing

if ($Mode -eq 'probe') { exit 0 }

if ($Mode -eq 'open') {
    $dialog = New-Object System.Windows.Forms.OpenFileDialog
    $dialog.CheckFileExists = $true
} else {
    $dialog = New-Object System.Windows.Forms.SaveFileDialog
    $dialog.OverwritePrompt = $true
}
$dialog.Filter = $Filter
$dialog.Title = $Title
$dialog.AddExtension = $true
if ($Suggested) { $dialog.FileName = $Suggested }
if ($Directory -and (Test-Path -LiteralPath $Directory)) {
    $dialog.InitialDirectory = $Directory
}

# The server runs with no window, so a dialog owned by nothing opens behind the
# browser and looks like nothing happened. An invisible top-most form is given
# to it as its owner, which puts it in front.
$owner = New-Object System.Windows.Forms.Form
$owner.TopMost = $true
$owner.ShowInTaskbar = $false
$owner.FormBorderStyle = [System.Windows.Forms.FormBorderStyle]::None
$owner.Size = New-Object System.Drawing.Size(1, 1)
$owner.Opacity = 0
$owner.StartPosition = [System.Windows.Forms.FormStartPosition]::CenterScreen

try {
    $owner.Show()
    $owner.Activate()
    if ($dialog.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) {
        Write-Output $dialog.FileName
    }
} finally {
    try { $owner.Close() } catch { }
    try { $owner.Dispose() } catch { }
    try { $dialog.Dispose() } catch { }
}
