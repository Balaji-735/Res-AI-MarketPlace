<#
.SYNOPSIS
  Load AGENT_A2A_URL, ACCESS_TOKEN, and QUESTION from test_url.env and call the marketplace agent A2A endpoint.

.DESCRIPTION
  1. Copy test_url.env.example to test_url.env
  2. Edit test_url.env with your purchase page URL and token
  3. From this project folder:  powershell -ExecutionPolicy Bypass -File .\test_url.ps1
#>
$ErrorActionPreference = "Stop"

function Read-DotEnv {
    param([Parameter(Mandatory)][string] $Path)
    $ht = @{}
    $raw = Get-Content -LiteralPath $Path -Raw -Encoding UTF8
    if ($null -eq $raw) { return $ht }
    # Strip UTF-8 BOM so the first key is not corrupted
    if ($raw.Length -gt 0 -and [int][char]$raw[0] -eq 0xFEFF) {
        $raw = $raw.Substring(1)
    }
    foreach ($line in ($raw -split "`r?`n")) {
        $line = $line.Trim()
        if (-not $line -or $line.StartsWith("#")) { continue }
        $ix = $line.IndexOf("=")
        if ($ix -lt 1) { continue }
        $key = $line.Substring(0, $ix).Trim()
        $val = $line.Substring($ix + 1).Trim()
        if (
            ($val.Length -ge 2) -and (
                ($val.StartsWith('"') -and $val.EndsWith('"')) -or
                ($val.StartsWith("'") -and $val.EndsWith("'"))
            )
        ) {
            $val = $val.Substring(1, $val.Length - 2)
        }
        $ht[$key] = $val
    }
    $ht
}

function Escape-JsonText([string] $s) {
    if ($null -eq $s) { return "" }
    return $s.Replace("\", "\\").Replace('"', '\"').Replace("`r", '\r').Replace("`n", '\n')
}

function Get-FirstAgentText($response) {
    if (-not $response.result) { return $null }
    $parts = $response.result.message.parts
    if (-not $parts) { return $null }
    foreach ($p in $parts) {
        if ($p.type -eq "text" -and $p.text) { return [string]$p.text }
    }
    return $null
}

$root = $PSScriptRoot
$envPath = Join-Path $root "test_url.env"
$examplePath = Join-Path $root "test_url.env.example"

if (-not (Test-Path -LiteralPath $envPath)) {
    Write-Host "Missing test_url.env in:" -ForegroundColor Yellow
    Write-Host "  $root" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Copy the example and edit it:" -ForegroundColor Cyan
    Write-Host "  Copy-Item -LiteralPath '$examplePath' -Destination '$envPath'" -ForegroundColor Gray
    exit 1
}

$cfg = Read-DotEnv -Path $envPath
$url = ([string]$cfg["AGENT_A2A_URL"]).Trim()
$token = ([string]$cfg["ACCESS_TOKEN"]).Trim()
$question = ([string]$cfg["QUESTION"]).Trim()
$showFullRaw = [string]$cfg["SHOW_FULL_JSON"]
$showFull = $showFullRaw.Trim().ToLowerInvariant() -in @("1", "true", "yes")

if (-not $url) {
    Write-Error "test_url.env: AGENT_A2A_URL is required (full .../agents/<id>/a2a URL from the purchase page)."
    exit 1
}
if (-not $token) {
    Write-Error "test_url.env: ACCESS_TOKEN is required (purchase bearer token)."
    exit 1
}
if (-not $question) {
    Write-Error "test_url.env: QUESTION is required."
    exit 1
}

$agentIdFromUrl = $null
if ($url -match '/agents/([^/]+)/a2a') {
    $agentIdFromUrl = $Matches[1]
    Write-Host "Agent id in URL: $agentIdFromUrl" -ForegroundColor DarkGray
    Write-Host "(ACCESS_TOKEN must be the token from purchasing THIS agent on the same PC/DB as the server.)" -ForegroundColor DarkGray
    Write-Host ""
}

if ($token -match 'replace-with|your-purchase|paste-your|example' -or $token.Length -lt 16) {
    Write-Host "Warning: ACCESS_TOKEN looks like a placeholder or is very short. Use the full token from the purchase page." -ForegroundColor Yellow
    Write-Host ""
}

$q = Escape-JsonText $question
$body = @"
{"jsonrpc":"2.0","id":"1","method":"message/send","params":{"message":{"role":"user","parts":[{"type":"text","text":"$q"}]}}}
"@

Write-Host "POST $url" -ForegroundColor DarkGray
Write-Host ""

try {
    $response = Invoke-RestMethod -Method Post -Uri $url `
        -Headers @{ Authorization = "Bearer $token" } `
        -ContentType "application/json; charset=utf-8" `
        -Body $body

    if ($showFull) {
        $response | ConvertTo-Json -Depth 25
    }
    else {
        $text = Get-FirstAgentText $response
        if ($text) {
            Write-Host "Agent:" -ForegroundColor Green
            Write-Host $text
        }
        else {
            Write-Host "(No text part in result; printing full JSON. Set SHOW_FULL_JSON=true to make this explicit.)" -ForegroundColor Yellow
            $response | ConvertTo-Json -Depth 25
        }
    }
}
catch {
    $detail = $_.ErrorDetails.Message
    if (-not $detail -and $_.Exception.Response) {
        $stream = $_.Exception.Response.GetResponseStream()
        if ($stream) {
            $reader = New-Object System.IO.StreamReader($stream)
            $reader.BaseStream.Position = 0
            $reader.DiscardBufferedData()
            $detail = $reader.ReadToEnd()
        }
    }
    if (-not $detail) { $detail = $_.Exception.Message }
    Write-Host "Request failed:" -ForegroundColor Red
    Write-Host $detail
    if ($detail -match "Invalid or inactive purchase token") {
        Write-Host ""
        Write-Host "This is almost never a broken URL. The server rejected your Bearer token." -ForegroundColor Yellow
        Write-Host "Fix checklist:" -ForegroundColor Yellow
        Write-Host "  1. Buy the SAME agent as in the URL (e.g. chinook-music-sql-agent) and copy THAT purchase token." -ForegroundColor Gray
        Write-Host "  2. Do not reuse a token from another agent (recommender vs SQL, etc.)." -ForegroundColor Gray
        Write-Host "  3. Run the marketplace from this folder so marketplace.db matches your purchase." -ForegroundColor Gray
        Write-Host "  4. Re-purchase if you deleted marketplace.db or switched machines." -ForegroundColor Gray
        if ($agentIdFromUrl) {
            Write-Host "  5. Your URL targets agent id: $agentIdFromUrl" -ForegroundColor Gray
        }
    }
    exit 1
}
