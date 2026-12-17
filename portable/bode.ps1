param(
    [string]$Ask = "",
    [string]$Model = "",
    [int]$Tokens = 80,
    [int]$Threads = 0,
    [switch]$Debug
)

$ErrorActionPreference = 'Continue'
try { chcp 65001 > $null } catch { }
[Console]::InputEncoding = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$OutputEncoding = [Text.UTF8Encoding]::new($false)

$here = Split-Path -Parent $MyInvocation.MyCommand.Path

# --- locate llama-completion.exe ---
$exe = Join-Path $here 'llama-completion.exe'
if (-not (Test-Path -LiteralPath $exe)) { $exe = Join-Path $here 'llama\llama-completion.exe' }
if (-not (Test-Path -LiteralPath $exe)) {
    Write-Host "找不到 llama-completion.exe，请确认解压完整。"
    exit 1
}

# --- locate GGUF model ---
if (-not $Model) {
    foreach ($n in @('Bode-35M-Q4_K_M.gguf', 'Bode-35M-Q8_0.gguf', 'Bode-35M-f16.gguf')) {
        $p = Join-Path $here $n
        if (Test-Path -LiteralPath $p) { $Model = $p; break }
    }
    if (-not $Model) {
        $g = Get-ChildItem -LiteralPath $here -Filter *.gguf -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($g) { $Model = $g.FullName }
    }
}
if (-not $Model -or -not (Test-Path -LiteralPath $Model)) {
    Write-Host "找不到 GGUF 模型文件（Bode-35M-Q4_K_M.gguf）。"
    exit 1
}
if (-not [IO.Path]::IsPathRooted($Model)) { $Model = Join-Path $here $Model }
if ($Threads -le 0) { $Threads = [Math]::Max(2, [Environment]::ProcessorCount) }

# --- retrieval library ---
$pairs = @()
$qaPath = Join-Path $here 'qa.json'
if (Test-Path -LiteralPath $qaPath) {
    try {
        $pairs = @(Get-Content -LiteralPath $qaPath -Raw -Encoding UTF8 | ConvertFrom-Json | ForEach-Object { $_ })
    } catch { $pairs = @() }
}

function ConvertTo-Key([string]$s) {
    if ($null -eq $s) { return "" }
    $s = $s.Trim()
    $s = [regex]::Replace($s, '^(问|q|Q)\s*[:：]\s*', '')
    $s = [regex]::Replace($s, '[\s？?！!。.，,；;：:、~～''"“”‘’（）()【】\[\]…—\-]+', '')
    return $s.ToLowerInvariant()
}

$index = New-Object System.Collections.ArrayList
foreach ($p in $pairs) {
    if ($null -eq $p -or $p.Count -lt 2) { continue }
    $rawQ = [string]$p[0]
    $ans = [string]$p[1]
    [void]$index.Add(@((ConvertTo-Key $rawQ), $rawQ, $ans))
}

function Find-Library([string]$key) {
    if (-not $key) { return $null }
    foreach ($it in $index) {
        if ($it[0] -eq $key) { return $it }
    }
    foreach ($it in $index) {
        $nq = $it[0]
        if ($nq.Length -ge 3 -and ($key.Contains($nq) -or $nq.Contains($key))) { return $it }
    }
    return $null
}

function Invoke-BodeModel([string]$prompt, [int]$n, [string]$temp, [string]$topK) {
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("bode_prompt_" + $PID + ".txt")
    [IO.File]::WriteAllText($tmp, $prompt, [Text.UTF8Encoding]::new($false))
    try {
        $raw = & $exe -m $Model -f $tmp -n $n -t $Threads --temp $temp --top-k $topK `
            --no-display-prompt --simple-io --no-warmup 2>$null | Out-String
    } finally {
        Remove-Item -LiteralPath $tmp -ErrorAction SilentlyContinue
    }
    return [string]$raw
}

function Remove-Noise([string]$raw, [string]$prompt) {
    $t = [string]$raw
    $t = $t -replace '\[end of text\]', ''
    $t = $t -replace "`r", ''
    $t = $t.Trim()
    if ($prompt -and $t.StartsWith($prompt)) { $t = $t.Substring($prompt.Length) }
    if ($t.StartsWith("答：")) { $t = $t.Substring(2) }
    foreach ($m in @("`n问：", "问：", "`n答：")) {
        $i = $t.IndexOf($m)
        if ($i -ge 0) { $t = $t.Substring(0, $i) }
    }
    $t = ($t -replace '\s+', ' ').Trim()
    return $t
}

function Get-Reply([string]$q) {
    $key = ConvertTo-Key $q
    if (-not $key) { return @("……", "无") }
    $hit = Find-Library $key
    if ($hit) {
        if ($Debug) { Write-Host ("[match] " + $hit[1]) -ForegroundColor DarkGray }
        return @([string]$hit[2], "检索")
    }
    if ($key.Contains("故事")) {
        $prompt = "从前，有一个小女孩"
        $raw = Invoke-BodeModel $prompt 160 0.8 50
        $body = Remove-Noise $raw $prompt
        if (-not $body) { $body = "……" }
        return @(($prompt + $body), "故事")
    }
    if ($key.StartsWith("从前")) {
        $raw = Invoke-BodeModel $q 160 0.8 50
        $body = Remove-Noise $raw $q
        if (-not $body) { $body = "……" }
        return @(($q.Trim() + $body), "故事")
    }
    $prompt = "问：" + $q.Trim() + "`n答："
    $raw = Invoke-BodeModel $prompt $Tokens "0.4" 40
    $body = Remove-Noise $raw $prompt
    $body = $body.TrimStart([char[]]'！!。.，,；;：:、~ ')
    if (-not $body) { $body = "……" }
    return @($body, "模型")
}

$modelName = Split-Path -Leaf $Model
if ($Ask) {
    $r = Get-Reply $Ask
    Write-Host ("Bode[{0}]: {1}" -f $r[1], $r[0])
    exit 0
}

Write-Host ("Bode-35M 便携版  |  模型: {0}  |  线程: {1}  |  问答库: {2} 条" -f $modelName, $Threads, $index.Count)
Write-Host "直接输入问题或故事，输入 退出 结束。（问答库命中秒回；其余由 35M 模型自由回答）"
Write-Host ("-" * 55)

while ($true) {
    Write-Host ""
    $q = Read-Host "你"
    if ($null -eq $q) { break }
    $q = ([string]$q).Trim()
    if (-not $q) { continue }
    if ($q -match '^(退出|exit|quit|q)$') { break }
    if ($q -eq '/help') {
        Write-Host "输入：任意问题 / 给我讲个故事吧 / 从前……   退出：退出"
        continue
    }
    $r = Get-Reply $q
    Write-Host ("Bode[{0}]: {1}" -f $r[1], $r[0]) -ForegroundColor Cyan
}
