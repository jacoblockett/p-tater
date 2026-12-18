; Inno Setup 6 installer script for P-Tater

[Setup]
AppId={{8E9D5C4A-3B72-4D9E-A8F1-5C21B60A9E12}
AppName=P-Tater
AppVersion=0.1.0
AppPublisher=P-Tater
AppPublisherURL=https://github.com/jacoblockett/p-tater
AppSupportURL=https://github.com/jacoblockett/p-tater/issues
DefaultDirName={localappdata}\Programs\P-Tater
DefaultGroupName=P-Tater
PrivilegesRequired=lowest
AllowNoIcons=yes
LicenseFile=..\LICENSE
SetupIconFile=..\assets\potato.ico
UninstallDisplayIcon={app}\P-Tater.exe
UninstallDisplayName=P-Tater
OutputDir=..\dist\installer
OutputBaseFilename=P-Tater-Setup-v0.1.0
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=force
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional options:"; Flags: unchecked
Name: "autostart"; Description: "Launch P-Tater when Windows starts"; GroupDescription: "Additional options:"; Flags: unchecked

[Files]
Source: "..\dist\P-Tater\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\P-Tater"; Filename: "{app}\P-Tater.exe"
Name: "{group}\Uninstall P-Tater"; Filename: "{uninstallexe}"
Name: "{autodesktop}\P-Tater"; Filename: "{app}\P-Tater.exe"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "P-Tater"; ValueData: """{app}\P-Tater.exe"""; Tasks: autostart; Flags: uninsdeletevalue

[Run]
Filename: "{app}\P-Tater.exe"; Description: "Launch P-Tater"; Flags: nowait postinstall skipifsilent

[Code]
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  DataDir: String;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    RegDeleteValue(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Run', 'P-Tater');
    if not UninstallSilent then
    begin
      DataDir := ExpandConstant('{userappdata}\P-Tater');
      if DirExists(DataDir) then
      begin
        if MsgBox('Remove saved P-Tater settings and dictation history in %APPDATA%\P-Tater?', mbConfirmation, MB_YESNO) = IDYES then
        begin
          DelTree(DataDir, True, True, True);
        end;
      end;
    end;
  end;
end;
