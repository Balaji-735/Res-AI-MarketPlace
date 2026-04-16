<#
.SYNOPSIS
  Call a purchased marketplace agent A2A endpoint from PowerShell (single question).

.NOTES
  For an interactive REPL in the terminal, use .\scripts\chat_marketplace_agent.ps1 with the same -Token and -AgentId.

.EXAMPLE
  .\scripts\call_marketplace_agent.ps1 -Token "YOUR_ACCESS_TOKEN" -AgentId "chinook-music-recommender-agent" -Question "Suggest songs like AC/DC"
#>
param(
    [Parameter(Mandatory = $true)]
    [string] $Token,

    [Parameter(Mandatory = $true)]
    [string] $AgentId,

    [Parameter(Mandatory = $true)]
    [string] $Question,

    [string] $BaseUrl = "http://127.0.0.1:8020"
)

function Escape-JsonText([string] $s) {
    if ($null -eq $s) { return "" }
    return $s.Replace('\', '\\').Replace('"', '\"').Replace("`r", '\r').Replace("`n", '\n')
}

$token = $Token.Trim()
if (-not $token) {
    Write-Error "Token is empty."
    exit 1
}

$q = Escape-JsonText $Question
$body = @"
{"jsonrpc":"2.0","id":"1","method":"message/send","params":{"message":{"role":"user","parts":[{"type":"text","text":"$q"}]}}}
"@

$uri = "$($BaseUrl.TrimEnd('/'))/agents/$AgentId/a2a"

try {
    $response = Invoke-RestMethod -Method Post -Uri $uri `
        -Headers @{ Authorization = "Bearer $token" } `
        -ContentType "application/json; charset=utf-8" `
        -Body $body
    $response | ConvertTo-Json -Depth 20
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
    Write-Error $detail
    exit 1
}
