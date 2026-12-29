[CmdletBinding()]
param([switch]$Apply, [switch]$Restore)

$ErrorActionPreference = 'Stop'
$pagefileTarget = 'D:\pagefile.sys'
$auditDirectory = 'D:\training\vn-lpr-pipeline\pagefile_setup'
$registryPath = 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management'
$minimumMiB = 16384
$maximumMiB = 32768
New-Item -ItemType Directory -Path $auditDirectory -Force | Out-Null
$backupPath = Join-Path $auditDirectory 'before.json'
$resultPath = Join-Path $auditDirectory 'result.json'

function Write-Result($value) {
    $value | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $resultPath -Encoding UTF8
    $value | ConvertTo-Json -Depth 10
}

$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($identity)
$administrator = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
$computer = Get-CimInstance Win32_ComputerSystem
$pagingEntries = @((Get-ItemProperty -LiteralPath $registryPath -Name PagingFiles).PagingFiles)
$usage = @(Get-CimInstance Win32_PageFileUsage | Select-Object Name,AllocatedBaseSize,CurrentUsage,PeakUsage)
$volume = Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='D:'"
if (-not $volume -or $volume.DriveType -ne 3) { throw 'D: must be a local fixed drive.' }
if ($volume.FreeSpace -lt 68GB) { throw 'D: needs 68 GiB free to retain training headroom and the maximum pagefile.' }

if (-not $Apply -and -not $Restore) {
    [ordered]@{status='review_only'; administrator=$administrator; target=$pagefileTarget;
        minimum_mib=$minimumMiB;maximum_mib=$maximumMiB;free_d_gib=[math]::Round($volume.FreeSpace/1GB,2);
        current_automatic=$computer.AutomaticManagedPagefile;current_entries=$pagingEntries;
        current_usage=$usage;physical_ram_guard_gib=4;commit_guard_fraction=0.90;
        changes='Add D: pagefile, keep C: managed; no reboot or training started by this script.'} |
        ConvertTo-Json -Depth 10
    exit 0
}

if (-not $administrator) {
    Write-Result ([ordered]@{status='windows_uac_required';target=$pagefileTarget;time_utc=[DateTime]::UtcNow.ToString('o')})
    $arguments = @('-NoProfile','-ExecutionPolicy','Bypass','-File',('"'+$PSCommandPath+'"'))
    if ($Restore) { $arguments += '-Restore' } else { $arguments += '-Apply' }
    Start-Process -FilePath (Join-Path $PSHOME 'powershell.exe') -Verb RunAs -WindowStyle Hidden -ArgumentList $arguments
    exit 0
}

try {
    if ($Restore) {
        $backup = Get-Content -LiteralPath $backupPath -Raw | ConvertFrom-Json
        Get-CimInstance Win32_ComputerSystem | Set-CimInstance -Property @{AutomaticManagedPagefile=[bool]$backup.automatic}
        New-ItemProperty -LiteralPath $registryPath -Name PagingFiles -PropertyType MultiString -Value ([string[]]$backup.entries) -Force | Out-Null
        Write-Result ([ordered]@{status='original_settings_restored';restart_required_to_remove_active_d_pagefile=$true;
            active_pagefile_not_deleted=$true;time_utc=[DateTime]::UtcNow.ToString('o')})
        exit 0
    }
    if (-not (Test-Path -LiteralPath $backupPath)) {
        [ordered]@{automatic=$computer.AutomaticManagedPagefile;entries=$pagingEntries;usage=$usage;
            time_utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json -Depth 10 |
            Set-Content -LiteralPath $backupPath -Encoding UTF8
    }

    # The same native operation used to add a pagefile at runtime; leave all
    # existing paging files active and preserve the previous boot configuration.
    Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
public static class TrainingPaging {
    [StructLayout(LayoutKind.Sequential)] struct Luid { public uint Low; public int High; }
    [StructLayout(LayoutKind.Sequential)] struct TokenPrivileges { public uint Count; public Luid Id; public uint Attributes; }
    [StructLayout(LayoutKind.Sequential)] struct UnicodeString { public ushort Length; public ushort MaximumLength; public IntPtr Buffer; }
    [DllImport("kernel32.dll")] static extern IntPtr GetCurrentProcess();
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
    [DllImport("advapi32.dll",SetLastError=true)] static extern bool OpenProcessToken(IntPtr p,uint a,out IntPtr t);
    [DllImport("advapi32.dll",CharSet=CharSet.Unicode,SetLastError=true)] static extern bool LookupPrivilegeValue(string s,string n,out Luid l);
    [DllImport("advapi32.dll",SetLastError=true)] static extern bool AdjustTokenPrivileges(IntPtr t,bool d,ref TokenPrivileges n,uint l,IntPtr p,IntPtr r);
    [DllImport("ntdll.dll")] static extern int NtCreatePagingFile(ref UnicodeString n,ref long min,ref long max,uint priority);
    public static uint Create(string path,long minimum,long maximum) {
        IntPtr token;
        if (!OpenProcessToken(GetCurrentProcess(),0x28,out token)) throw new Win32Exception(Marshal.GetLastWin32Error());
        try {
            Luid luid;
            if (!LookupPrivilegeValue(null,"SeCreatePagefilePrivilege",out luid)) throw new Win32Exception(Marshal.GetLastWin32Error());
            TokenPrivileges privilege=new TokenPrivileges {Count=1,Id=luid,Attributes=2};
            if (!AdjustTokenPrivileges(token,false,ref privilege,0,IntPtr.Zero,IntPtr.Zero)) throw new Win32Exception(Marshal.GetLastWin32Error());
            int error=Marshal.GetLastWin32Error();
            if (error!=0) throw new Win32Exception(error);
            string nativePath=@"\??\"+path;
            UnicodeString name=new UnicodeString {Length=(ushort)(nativePath.Length*2),MaximumLength=(ushort)((nativePath.Length+1)*2),Buffer=Marshal.StringToHGlobalUni(nativePath)};
            try { return unchecked((uint)NtCreatePagingFile(ref name,ref minimum,ref maximum,0)); }
            finally { Marshal.FreeHGlobal(name.Buffer); }
        } finally { CloseHandle(token); }
    }
}
'@
    $alreadyActive = @(Get-CimInstance Win32_PageFileUsage | Where-Object { $_.Name -eq $pagefileTarget -and $_.AllocatedBaseSize -ge $minimumMiB }).Count -gt 0
    $nativeStatus = if ($alreadyActive) { [uint32]0 } else { [TrainingPaging]::Create($pagefileTarget,([long]$minimumMiB*1MB),([long]$maximumMiB*1MB)) }

    $desiredEntries = @()
    foreach ($item in $pagingEntries) {
        if ($item -eq '?:\pagefile.sys') { $desiredEntries += 'C:\pagefile.sys 0 0' }
        elseif ($item -notlike 'D:\pagefile.sys*') { $desiredEntries += $item }
    }
    if (-not ($desiredEntries | Where-Object { $_ -like 'C:\pagefile.sys*' })) { $desiredEntries += 'C:\pagefile.sys 0 0' }
    $desiredEntries += "$pagefileTarget $minimumMiB $maximumMiB"
    Get-CimInstance Win32_ComputerSystem | Set-CimInstance -Property @{AutomaticManagedPagefile=$false}
    New-ItemProperty -LiteralPath $registryPath -Name PagingFiles -PropertyType MultiString -Value ([string[]]$desiredEntries) -Force | Out-Null
    Start-Sleep -Seconds 2
    $active = @(Get-CimInstance Win32_PageFileUsage | Select-Object Name,AllocatedBaseSize,CurrentUsage,PeakUsage)
    $dActive = @($active | Where-Object { $_.Name -eq $pagefileTarget -and $_.AllocatedBaseSize -ge $minimumMiB }).Count -gt 0
    Write-Result ([ordered]@{status=$(if($dActive){'active'}else{'configured_restart_required'});
        native_status=('0x{0:X8}' -f $nativeStatus);target=$pagefileTarget;minimum_mib=$minimumMiB;maximum_mib=$maximumMiB;
        boot_entries=$desiredEntries;active_usage=$active;physical_ram_guard_gib=4;commit_guard_fraction=0.90;
        backup=$backupPath;time_utc=[DateTime]::UtcNow.ToString('o')})
} catch {
    Write-Result ([ordered]@{status='failed';error=$_.Exception.Message;backup=$backupPath;time_utc=[DateTime]::UtcNow.ToString('o')})
    throw
}
