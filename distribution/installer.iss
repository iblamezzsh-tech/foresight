#define AppName "Foresight Studio"
#ifndef AppVersion
#define AppVersion "0.1.0"
#endif
[Setup]
AppId=ForesightStudio-{#AppVersion}
UsePreviousAppDir=no
AppName={#AppName}
AppVersion={#AppVersion}
DefaultDirName={localappdata}\Foresight Studio\versions\{#AppVersion}
DisableDirPage=yes
DefaultGroupName=Foresight Studio
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=ForesightStudio-{#AppVersion}
Compression=lzma2/fast
SolidCompression=yes
Uninstallable=yes
CloseApplications=no
[Files]
Source: "..\build\studio-runtime\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
[Icons]
Name: "{userprograms}\Foresight Studio"; Filename: "{app}\pythonw.exe"; Parameters: "-m studio"; WorkingDir: "{app}"
Name: "{userdesktop}\Foresight Studio"; Filename: "{app}\pythonw.exe"; Parameters: "-m studio"; WorkingDir: "{app}"
