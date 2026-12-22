<#
.SYNOPSIS
  Syncs a signed Magpie GitHub Release (CleoCheng/magpie) to the unified
  dual-node self-hosted Release Hub (Primary: https://mangor.cn:12896/magpie,
  Backup: https://22oi.com/magpie) with domestic Primary -> Backup replication.

.DESCRIPTION
  1. Downloads release artifacts + SHA256SUMS + SHA256SUMS.sig + attestations.jsonl
     from GitHub Release (auto-using Windows system proxy if enabled).
  2. Verifies every downloaded file's SHA-256 locally against SHA256SUMS.
  3. Uploads mirrored files once to Primary (mangor.cn:19109) via isolated
     `magpie-deploy` SSH user and publishes `/opt/releases/magpie/releases/files/<tag>/`.
  4. Replicates every file from Primary -> Backup (22oi.com / 47.116.58.115)
     directly over domestic China HTTPS (~8 MB/s) and verifies SHA-256 on server.
  5. Atomically swaps `api/notes.json` and `api/latest.json` on Backup first,
     then Primary, and verifies live HTTPS 200 responses on both nodes.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Tag,
    [ValidateSet("Desktop", "All")][string]$Scope = "Desktop",
    [string]$Repo = "CleoCheng/magpie",
    [string]$KeyDir = "D:\Documents\Servers\服务器配置信息\magpie-release-keys",
    [string]$WorkDir = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$Version = $Tag.Trim().TrimStart("v")
$TagName = "v$Version"
$PrimaryBase = "https://mangor.cn:12896/magpie"
$BackupBase  = "https://22oi.com/magpie"

$SshKey = Join-Path $KeyDir "magpie-deploy-ed25519"
$KnownHosts = Join-Path $KeyDir "known_hosts"
if (!(Test-Path $SshKey) -or !(Test-Path $KnownHosts)) {
    throw "Missing deploy SSH key or known_hosts in $KeyDir"
}

$SshOpts = @(
    "-i", $SshKey,
    "-o", "IdentitiesOnly=yes",
    "-o", "BatchMode=yes",
    "-o", "StrictHostKeyChecking=yes",
    "-o", "UserKnownHostsFile=$KnownHosts",
    "-o", "ConnectTimeout=15",
    "-o", "ServerAliveInterval=20",
    "-o", "ServerAliveCountMax=3",
    "-o", "LogLevel=ERROR"
)

if (-not $WorkDir) {
    $WorkDir = Join-Path ([IO.Path]::GetTempPath()) ("magpie-sync-" + $TagName)
}
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null

# Detect Windows system proxy for GitHub downloads
$Proxy = ""
$inet = Get-ItemProperty "HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings" -ErrorAction SilentlyContinue
if ($inet -and $inet.ProxyEnable -eq 1 -and $inet.ProxyServer) {
    $Proxy = "http://" + ($inet.ProxyServer -replace "^https?://", "")
}

function Invoke-GitHubDownload([string]$AssetName, [string]$OutPath) {
    $url = "https://github.com/$Repo/releases/download/$TagName/$([Uri]::EscapeDataString($AssetName))"
    $args = @("-fsSL", "--retry", "3", "--retry-delay", "2", "--connect-timeout", "15", "-o", $OutPath)
    if ($Proxy) { $args += @("-x", $Proxy) }
    $args += $url
    & curl.exe @args
    if ($LASTEXITCODE -ne 0) { throw "Failed to download $AssetName from GitHub" }
}

function Invoke-Remote([string]$HostName, [int]$Port, [string]$Script, [switch]$Capture) {
    $lf = $Script.Replace("`r`n", "`n").Replace("`r", "`n")
    $b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($lf))
    if ($Capture) {
        $out = & ssh.exe @SshOpts -p "$Port" "magpie-deploy@$HostName" "echo '$b64' | base64 -d | bash"
        if ($LASTEXITCODE -ne 0) { throw "Remote command failed on ${HostName}:${Port}" }
        return (($out -join "`n").Trim())
    }
    & ssh.exe @SshOpts -p "$Port" "magpie-deploy@$HostName" "echo '$b64' | base64 -d | bash"
    if ($LASTEXITCODE -ne 0) { throw "Remote command failed on ${HostName}:${Port}" }
}

Write-Host "=== [1/5] Fetching signed metadata for $TagName ===" -ForegroundColor Cyan
$metaFiles = @("SHA256SUMS", "SHA256SUMS.sig", "attestations.jsonl", "latest-primary.json", "latest-backup.json", "notes-entry.json")
foreach ($mf in $metaFiles) {
    $dst = Join-Path $WorkDir $mf
    Invoke-GitHubDownload $mf $dst
}

# Parse SHA256SUMS
$sumsText = [IO.File]::ReadAllText((Join-Path $WorkDir "SHA256SUMS"), [Text.UTF8Encoding]::new($false))
$allAssets = @()
foreach ($line in ($sumsText -split "`n")) {
    $t = $line.Trim()
    if (-not $t) { continue }
    $parts = $t -split "\s+", 2
    if ($parts.Count -ne 2) { continue }
    $allAssets += [pscustomobject]@{
        Hash = $parts[0].ToLowerInvariant()
        Name = $parts[1].TrimStart("*")
    }
}
if ($allAssets.Count -eq 0) { throw "SHA256SUMS is empty" }

$mirrorAssets = if ($Scope -eq "All") {
    $allAssets
} else {
    $allAssets | Where-Object {
        $_.Name -match "^magpie-(windows-(amd64|arm64)\.exe|darwin-(arm64|amd64)\.(zip|dmg))$"
    }
}
$mirrorNames = @($mirrorAssets | ForEach-Object Name)
Write-Host ("Scope={0}: mirroring {1}/{2} binaries ({3})" -f $Scope, $mirrorAssets.Count, $allAssets.Count, ($mirrorNames -join ", "))

Write-Host "=== [2/5] Downloading & verifying mirrored binaries from GitHub ===" -ForegroundColor Cyan
foreach ($a in $mirrorAssets) {
    $local = Join-Path $WorkDir $a.Name
    if (Test-Path $local) {
        $cur = (Get-FileHash -Algorithm SHA256 -LiteralPath $local).Hash.ToLowerInvariant()
        if ($cur -eq $a.Hash) {
            Write-Host "  [cached] $($a.Name)"
            continue
        }
    }
    Write-Host "  [download] $($a.Name) ..."
    Invoke-GitHubDownload $a.Name $local
    $got = (Get-FileHash -Algorithm SHA256 -LiteralPath $local).Hash.ToLowerInvariant()
    if ($got -ne $a.Hash) {
        throw "SHA-256 mismatch for $($a.Name): got $got want $($a.Hash)"
    }
}

# Adjust latest-primary.json & latest-backup.json so non-mirrored assets point directly to GitHub
# while mirrored assets point to Primary -> Backup -> GitHub (signed Sums/Sig remain byte-identical!)
foreach ($pair in @(
    @{ File = "latest-primary.json"; Main = $PrimaryBase; Alt = $BackupBase },
    @{ File = "latest-backup.json";  Main = $BackupBase;  Alt = $PrimaryBase }
)) {
    $p = Join-Path $WorkDir $pair.File
    $obj = Get-Content -Raw -LiteralPath $p | ConvertFrom-Json
    foreach ($a in $allAssets) {
        $assetObj = $obj.assets.($a.Name)
        if (-not $assetObj) { continue }
        $q = [Uri]::EscapeDataString($a.Name)
        $ghUrl = "https://github.com/$Repo/releases/download/$TagName/$q"
        if ($mirrorNames -contains $a.Name) {
            $assetObj.url = "$($pair.Main)/files/$TagName/$q"
            $assetObj.backup = "$($pair.Alt)/files/$TagName/$q"
            $assetObj.github = $ghUrl
        } else {
            $assetObj.url = $ghUrl
            $assetObj.PSObject.Properties.Remove("backup")
            $assetObj.github = $ghUrl
        }
    }
    [IO.File]::WriteAllText($p, ($obj | ConvertTo-Json -Depth 8) + "`n", [Text.UTF8Encoding]::new($false))
}

# Write subset SHA256SUMS for server-side verification of mirrored files
$subsetSums = ($mirrorAssets | ForEach-Object { "$($_.Hash)  $($_.Name)" }) -join "`n"
$subsetSumsPath = Join-Path $WorkDir "MIRROR.SHA256SUMS"
[IO.File]::WriteAllText($subsetSumsPath, $subsetSums + "`n", [Text.UTF8Encoding]::new($false))

Write-Host "=== [3/5] Uploading mirrored files to Primary (mangor.cn:12896) ===" -ForegroundColor Cyan
Invoke-Remote "mangor.cn" 19109 @"
set -euo pipefail
mkdir -p '/opt/releases/magpie/stage/$TagName' /opt/releases/magpie/releases/api /opt/releases/magpie/releases/files /opt/releases/magpie/backups
"@

$primaryUpload = @(
    (Join-Path $WorkDir "SHA256SUMS"),
    (Join-Path $WorkDir "SHA256SUMS.sig"),
    (Join-Path $WorkDir "attestations.jsonl"),
    (Join-Path $WorkDir "MIRROR.SHA256SUMS"),
    (Join-Path $WorkDir "latest-primary.json"),
    (Join-Path $WorkDir "notes-entry.json")
)
foreach ($f in $primaryUpload) {
    & scp.exe @SshOpts -q -P 19109 $f "magpie-deploy@mangor.cn:/opt/releases/magpie/stage/$TagName/"
    if ($LASTEXITCODE -ne 0) { throw "SCP metadata failed on mangor.cn" }
}
foreach ($a in $mirrorAssets) {
    # Skip upload if already present with matching SHA-256 in Primary releases/ or stage/
    $checkScript = @'
set -euo pipefail
if [ -f '/opt/releases/magpie/releases/files/__TAG__/__NAME__' ] && echo '__HASH__  /opt/releases/magpie/releases/files/__TAG__/__NAME__' | sha256sum -c - >/dev/null 2>&1; then
  echo releases
elif [ -f '/opt/releases/magpie/stage/__TAG__/__NAME__' ] && echo '__HASH__  /opt/releases/magpie/stage/__TAG__/__NAME__' | sha256sum -c - >/dev/null 2>&1; then
  echo stage
else
  echo missing
fi
'@.Replace("__TAG__", $TagName).Replace("__NAME__", $a.Name).Replace("__HASH__", $a.Hash)
    $have = Invoke-Remote "mangor.cn" 19109 $checkScript -Capture
    if ($have -eq "releases") {
        Write-Host "  [primary cached] $($a.Name)"
        Invoke-Remote "mangor.cn" 19109 "cp -p '/opt/releases/magpie/releases/files/$TagName/$($a.Name)' '/opt/releases/magpie/stage/$TagName/$($a.Name)'"
    } elseif ($have -eq "stage") {
        Write-Host "  [primary staged] $($a.Name)"
    } else {
        Write-Host "  [primary upload] $($a.Name) ..."
        & scp.exe @SshOpts -P 19109 (Join-Path $WorkDir $a.Name) "magpie-deploy@mangor.cn:/opt/releases/magpie/stage/$TagName/$($a.Name)"
        if ($LASTEXITCODE -ne 0) { throw "SCP $($a.Name) failed on mangor.cn" }
    }
}

# Publish Primary files/ directory (NOT latest.json yet) so Backup can pull from Primary over fast domestic HTTPS
$publishPrimaryScript = @'
set -euo pipefail
BASE=/opt/releases/magpie
STAGE="$BASE/stage/__TAG__"
FILES="$BASE/releases/files/__TAG__"
cd "$STAGE"
sha256sum -c MIRROR.SHA256SUMS >/dev/null
chmod 644 *
rm -rf "${FILES}.next"
mkdir -p "${FILES}.next"
cp -p magpie-* SHA256SUMS SHA256SUMS.sig attestations.jsonl "${FILES}.next/"
chmod 755 "${FILES}.next"
if [ -d "$FILES" ]; then rm -rf "${FILES}.prev"; mv "$FILES" "${FILES}.prev"; fi
mv "${FILES}.next" "$FILES"
rm -rf "${FILES}.prev"
echo PRIMARY_FILES_READY=__TAG__
'@.Replace("__TAG__", $TagName)
Invoke-Remote "mangor.cn" 19109 $publishPrimaryScript

Write-Host "=== [4/5] Replicating Primary -> Backup (22oi.com) via domestic HTTPS ===" -ForegroundColor Cyan
Invoke-Remote "47.116.58.115" 22 @"
set -euo pipefail
rm -rf '/opt/releases/magpie/stage/$TagName'
mkdir -p '/opt/releases/magpie/stage/$TagName' /opt/releases/magpie/releases/api /opt/releases/magpie/releases/files /opt/releases/magpie/backups
"@

foreach ($f in @("MIRROR.SHA256SUMS", "latest-backup.json", "notes-entry.json")) {
    & scp.exe @SshOpts -q -P 22 (Join-Path $WorkDir $f) "magpie-deploy@47.116.58.115:/opt/releases/magpie/stage/$TagName/"
    if ($LASTEXITCODE -ne 0) { throw "SCP $f failed on 22oi.com" }
}

$pullList = (@("SHA256SUMS", "SHA256SUMS.sig", "attestations.jsonl") + $mirrorNames) -join " "
$publishBackupScript = @'
set -euo pipefail
BASE=/opt/releases/magpie
STAGE="$BASE/stage/__TAG__"
FILES="$BASE/releases/files/__TAG__"
cd "$STAGE"
for name in __PULL__; do
  echo "  [22oi<-mangor] $name"
  curl -fsSL --retry 3 --connect-timeout 15 --max-time 300 "__PRIMARY__/files/__TAG__/$name" -o "$name"
done
sha256sum -c MIRROR.SHA256SUMS >/dev/null
chmod 644 *
rm -rf "${FILES}.next"
mkdir -p "${FILES}.next"
cp -p magpie-* SHA256SUMS SHA256SUMS.sig attestations.jsonl "${FILES}.next/"
chmod 755 "${FILES}.next"
if [ -d "$FILES" ]; then rm -rf "${FILES}.prev"; mv "$FILES" "${FILES}.prev"; fi
mv "${FILES}.next" "$FILES"
rm -rf "${FILES}.prev"
echo BACKUP_FILES_READY=__TAG__
'@.Replace("__TAG__", $TagName).Replace("__PULL__", $pullList).Replace("__PRIMARY__", $PrimaryBase)
Invoke-Remote "47.116.58.115" 22 $publishBackupScript

Write-Host "=== [5/5] Atomically activating latest.json & notes.json (Backup -> Primary) ===" -ForegroundColor Cyan
$activateTpl = @'
set -euo pipefail
BASE=/opt/releases/magpie
STAGE="$BASE/stage/__TAG__"
API="$BASE/releases/api"
if [ -f "$API/latest.json" ]; then
  cp -p "$API/latest.json" "$BASE/backups/latest-$(date -u +%Y%m%d%H%M%S).json"
fi
python3 - "$API/notes.json" "$STAGE/notes-entry.json" "$STAGE/notes.json" <<'PY'
import json, pathlib, sys
cur_path, entry_path, out_path = map(pathlib.Path, sys.argv[1:4])
entry = json.loads(entry_path.read_text(encoding="utf-8"))
releases = []
if cur_path.is_file():
    try:
        releases = json.loads(cur_path.read_text(encoding="utf-8")).get("releases", [])
    except Exception:
        releases = []
releases = [entry] + [r for r in releases if r.get("version") != entry.get("version")]
out_path.write_text(json.dumps({"releases": releases[:100]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
chmod 644 "$STAGE/notes.json" "$STAGE/__FEED__"
mv -f "$STAGE/notes.json" "$API/notes.json"
mv -f "$STAGE/__FEED__" "$API/latest.json"
rm -rf "$STAGE"
echo ACTIVATED=__TAG__
'@

Invoke-Remote "47.116.58.115" 22 ($activateTpl.Replace("__TAG__", $TagName).Replace("__FEED__", "latest-backup.json"))
Invoke-Remote "mangor.cn" 19109 ($activateTpl.Replace("__TAG__", $TagName).Replace("__FEED__", "latest-primary.json"))

foreach ($u in @("$BackupBase/api/latest", "$PrimaryBase/api/latest")) {
    $raw = & curl.exe -fsSL --noproxy '*' --max-time 15 $u
    $v = ($raw | ConvertFrom-Json).version
    if ($v -ne $Version) { throw "Verify failed on ${u}: got '$v', want '$Version'" }
    Write-Host "Verified $u -> version=$v" -ForegroundColor Green
}
