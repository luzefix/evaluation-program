; Inno Setup script: Windows installer for colleagues (per-user, no admin rights needed).
; Built by .github/workflows/release.yml after pyinstaller; locally:
;     pyinstaller --noconfirm evaluation_program.spec
;     iscc /DAppVersion=0.2.0 installer\evalprog.iss
; Result: installer\Output\EvaluationProgram-<version>-setup.exe

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{6F3C2A4E-8B1D-4F2A-9C55-3E7D1B0A9E21}
AppName=Evaluation Program
AppVersion={#AppVersion}
AppPublisher=Evaluation Program
DefaultDirName={localappdata}\Programs\EvaluationProgram
DefaultGroupName=Evaluation Program
PrivilegesRequired=lowest
OutputBaseFilename=EvaluationProgram-{#AppVersion}-setup
SetupIconFile=..\assets\evalprog.ico
UninstallDisplayIcon={app}\EvaluationProgram.exe
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
DisableProgramGroupPage=yes

[Files]
Source: "..\dist\EvaluationProgram\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Evaluation Program"; Filename: "{app}\EvaluationProgram.exe"
Name: "{autodesktop}\Evaluation Program"; Filename: "{app}\EvaluationProgram.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Desktop shortcut"; Flags: unchecked

[Run]
Filename: "{app}\EvaluationProgram.exe"; Description: "Start Evaluation Program"; Flags: nowait postinstall skipifsilent
