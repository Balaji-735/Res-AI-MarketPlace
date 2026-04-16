<#
.SYNOPSIS
  Interactive terminal chat with a purchased marketplace agent via its A2A URL.

.DESCRIPTION
  After purchase, the marketplace shows:
    - Developer A2A API URL: http://127.0.0.1:8020/agents/<agent_id>/a2a
    - Access token (Bearer)
  This script uses exactly those: POST jsonrpc "message/send" with your token.

  From the project directory:
    .\scripts\chat_marketplace_agent.ps1 -Token "PASTE_TOKEN" -AgentId "chinook-music-recommender-agent"

.EXAMPLE
  .\scripts\chat_marketplace_agent.ps1 -Token "$env:AGENT_TOKEN" -AgentId "chinook-music-sql-agent"
#>
param(
    [Parameter(Mandatory = $true)]
    [string] $Token,

    [Parameter(Mandatory = $true)]
    [string] $AgentId,

    [string] $BaseUrl = "http://127.0.0.1:8020",

    [switch] $ShowFullJson
)

function Escape-JsonText([string] $s) {
    if ($null -eq $s) { return "" }
    return $s.Replace('\', '\\').Replace('"', '\"').Replace("`r", '\r').Replace("`n", '\n')
}

function Get-FirstTextPart($response) {
    if (-not $response.result) { return $null }
    $parts = $response.result.message.parts
    if (-not $parts) { return $null }
    foreach ($p in $parts) {
        if ($p.type -eq "text" -and $p.text) { return [string]$p.text }
    }
    return $null
}

$token = $Token.Trim()
if (-not $token) {
    Write-Error "Token is empty."
    exit 1
}

$base = $BaseUrl.TrimEnd('/')
$uri = "$base/agents/$AgentId/a2a"

Write-Host ""
Write-Host "Marketplace agent chat (A2A)" -ForegroundColor Cyan
Write-Host "  URI:   $uri"
Write-Host "  Agent: $AgentId"
Write-Host "Type your message. Commands: quit | exit | q" -ForegroundColor DarkGray
Write-Host ""

$rid = 1
while ($true) {
    $line = Read-Host "You"
    if ($null -eq $line) { continue }
    $line = $line.Trim()
    if ($line -match '^(quit|exit|q)$') { break }
    if (-not $line) { continue }

    $rid++
    $q = Escape-JsonText $line
    $body = @"
{"jsonrpc":"2.0","id":"$rid","method":"message/send","params":{"message":{"role":"user","parts":[{"type":"text","text":"$q"}]}}}
"@

    try {
        $response = Invoke-RestMethod -Method Post -Uri $uri `
            -Headers @{ Authorization = "Bearer $token" } `
            -ContentType "application/json; charset=utf-8" `
            -Body $body

        if ($ShowFullJson) {
            $response | ConvertTo-Json -Depth 25
        }
        else {
            $text = Get-FirstTextPart $response
            if ($text) {
                Write-Host ""
                Write-Host "Agent:" -ForegroundColor Green
                Write-Host $text
                Write-Host ""
            }
            else {
                Write-Host "(No text part in response; use -ShowFullJson to inspect.)" -ForegroundColor Yellow
                $response | ConvertTo-Json -Depth 15
            }
        }
    }
    catch {
        $detail = $_.ErrorDetails.Message
        if (-not $detail -and $_.Exception.Response) {
            $reader = New-Object System.IO.StreamReader($_.Exception.Response.GetResponseStream())
            $reader.BaseStream.Position = 0
            $reader.DiscardBufferedData()
            $detail = $reader.ReadToEnd()
        }
        if (-not $detail) { $detail = $_.Exception.Message }
        Write-Host "Error: $detail" -ForegroundColor Red
    }
}

Write-Host "Bye." -ForegroundColor DarkGray
