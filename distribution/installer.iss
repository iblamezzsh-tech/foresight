#define AppName "Foresight Studio"
#ifndef AppVersion
#define AppVersion "0.3.0"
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
Name: "{userprograms}\Foresight Studio"; Filename: "{app}\pythonw.exe"; Parameters: "-I -m studio.launcher"; WorkingDir: "{app}"; Check: not IsUpdateInstall
Name: "{userdesktop}\Foresight Studio"; Filename: "{app}\pythonw.exe"; Parameters: "-I -m studio.launcher"; WorkingDir: "{app}"; Check: not IsUpdateInstall


[Code]
function IsUpdateInstall: Boolean;
begin
  Result := ExpandConstant('{param:STUDIOUPDATE|0}') = '1';
end;
