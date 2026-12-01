# Run once: creates the shortcut "Evaluation Program" on the desktop (starts EvalProg.bat).
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$desktop = [Environment]::GetFolderPath("Desktop")
$lnk = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $desktop "Evaluation Program.lnk"))
$lnk.TargetPath = Join-Path $here "EvalProg.bat"
$lnk.WorkingDirectory = $here
$lnk.WindowStyle = 7
$lnk.IconLocation = (Join-Path $here "assets/evalprog.ico") + ",0"
$lnk.Description = "Evaluation program (thin films)"
$lnk.Save()
Write-Host "Shortcut created: $desktop\Evaluation Program.lnk"
