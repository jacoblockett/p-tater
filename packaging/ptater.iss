; Inno Setup 6 installer script for P-Tater

#ifndef AppVersion
  #define AppVersion "1.3.4"
#endif

[Setup]
AppId={{8E9D5C4A-3B72-4D9E-A8F1-5C21B60A9E12}
AppName=P-Tater
AppVersion={#AppVersion}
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
OutputBaseFilename=P-Tater-Setup-v{#AppVersion}
Compression=lzma2/max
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
Filename: "{win}\explorer.exe"; Parameters: """{app}\P-Tater.exe"""; Description: "Launch P-Tater"; Flags: nowait postinstall skipifsilent

[Code]
function IsPTaterRunning(): Boolean;
begin
  Result := CheckForMutexes('Local\PTaterDictationSingleInstance');
end;

function StopPTaterProcess(): Boolean;
var
  ResultCode: Integer;
begin
  Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /IM P-Tater.exe /T', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  Sleep(500);
  Result := not IsPTaterRunning();
end;

function EnsurePTaterStopped(ActionText: String; IsSilent: Boolean): Boolean;
begin
  Result := True;
  if not IsPTaterRunning() then
    Exit;

  if IsSilent then
  begin
    Result := StopPTaterProcess();
    Exit;
  end;

  if MsgBox(
    'P-Tater is currently running and must be closed before ' + ActionText + '.' + #13#10#13#10 +
    'Close P-Tater now and continue?',
    mbConfirmation,
    MB_YESNO
  ) = IDYES then
  begin
    if not StopPTaterProcess() then
    begin
      MsgBox(
        'Could not close P-Tater automatically. Please quit P-Tater from the system tray and try again.',
        mbError,
        MB_OK
      );
      Result := False;
    end;
  end
  else
  begin
    Result := False;
  end;
end;

function InitializeSetup(): Boolean;
begin
  Result := EnsurePTaterStopped('installing or updating', WizardSilent);
end;

function InitializeUninstall(): Boolean;
begin
  Result := EnsurePTaterStopped('uninstalling', UninstallSilent);
end;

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
