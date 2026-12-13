<#
.SYNOPSIS
    docs/review_workflow.md の Step 2 に従い、PowerShell から Codex CLI を読み取り専用で実行し、
    レビュー結果を private/review_notes.md へ自動保存します。

.EXAMPLE
    # コミット前の未コミット変更（ステージ済み含む）をレビュー
    powershell -ExecutionPolicy Bypass -File .\scripts\codex_review.ps1

.EXAMPLE
    # コミット済みのブランチ全体（main..HEAD）をレビュー
    powershell -ExecutionPolicy Bypass -File .\scripts\codex_review.ps1 -BranchDiff

.EXAMPLE
    # モデルと推論強度を指定してレビュー
    powershell -ExecutionPolicy Bypass -File .\scripts\codex_review.ps1 -Model gpt-6.3-astra -ReasoningEffort high

.EXAMPLE
    # Codex を呼ばずに生成プロンプトと対象ファイルのみ確認
    powershell -ExecutionPolicy Bypass -File .\scripts\codex_review.ps1 -DryRun
#>
[CmdletBinding()]
param(
    [switch]$BranchDiff,
    [string]$BaseBranch = "main",
    [string]$Model = "",
    [string]$ReasoningEffort = "",
    [string]$ExtraContext = "",
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# 保存先は Git 管理外の private/review_notes.md に固定（既存コード・DB の誤上書き防止）
$fixedOutputRelativePath = "private/review_notes.md"

# 日本語文字化けを防ぐため入出力を UTF-8 に統一
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$OutputEncoding = $utf8NoBom
try {
    [Console]::InputEncoding = $utf8NoBom
    [Console]::OutputEncoding = $utf8NoBom
} catch {
    # 非対話ホストではコンソールエンコーディング変更をスキップ
}

# リポジトリルートを取得
$repoRoot = (git rev-parse --show-toplevel 2>$null)
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($repoRoot)) {
    throw "Git リポジトリ内で実行してください。"
}
$repoRoot = $repoRoot.Trim()
$currentBranch = (git -C $repoRoot rev-parse --abbrev-ref HEAD).Trim()
$headShort = (git -C $repoRoot rev-parse --short HEAD).Trim()

# 差分有無の事前チェック
if ($BranchDiff) {
    $null = git -C $repoRoot rev-parse --verify $BaseBranch 2>$null
    if ($LASTEXITCODE -ne 0) {
        throw "比較ベースブランチ '$BaseBranch' が見つかりません。"
    }
    $changedFiles = @(git -C $repoRoot diff --name-only "$BaseBranch..HEAD")
    $targetModeLabel = "ブランチ差分 (git diff $BaseBranch..HEAD)"
    $diffInstruction = "ブランチ全体の差分（git diff $BaseBranch..HEAD）"
} else {
    $changedFiles = @(git -C $repoRoot status --porcelain)
    $targetModeLabel = "未コミット変更 (git status / git diff / git diff --cached)"
    $diffInstruction = "現在の作業ツリーの差分（git status、git diff、git diff --cached、および未追跡の新規ファイル）"
}

if ($changedFiles.Count -eq 0) {
    Write-Host "[スキップ] レビュー対象の差分がありません（$targetModeLabel）。" -ForegroundColor Yellow
    Write-Host "           $fixedOutputRelativePath は更新していません（前回のメモが残っている場合は参照しないでください）。" -ForegroundColor Yellow
    exit 0
}

# プロンプト組み立て（docs/review_workflow.md Step 2 準拠）
$promptLines = @(
    "docs/review_workflow.md の「Step 2」に従って、$diffInstruction をレビューしてください。"
    "コードや DB は一切編集せず、報告のみを行ってください。"
    "出力は「重要度（高・中・低）／該当ファイル・行／問題点（事実）／修正案」の簡潔な表形式でまとめ、問題がなければ「重大な指摘なし」と明記してください。"
)
if (-not [string]::IsNullOrWhiteSpace($ExtraContext)) {
    $promptLines += ""
    $promptLines += "【今回の変更の補足】"
    $promptLines += $ExtraContext
}
$prompt = ($promptLines -join "`n") + "`n"

Write-Host "=== Codex 日常レビュー ===" -ForegroundColor Cyan
Write-Host "ブランチ  : $currentBranch ($headShort)"
Write-Host "対象モード: $targetModeLabel"
Write-Host "対象件数  : $($changedFiles.Count) 件"
if (-not [string]::IsNullOrWhiteSpace($Model)) {
    Write-Host "モデル    : $Model"
}
if (-not [string]::IsNullOrWhiteSpace($ReasoningEffort)) {
    Write-Host "推論強度  : $ReasoningEffort"
}

if ($DryRun) {
    Write-Host ""
    Write-Host "[DryRun] 対象ファイル:" -ForegroundColor Yellow
    $changedFiles | ForEach-Object { Write-Host "  $_" }
    Write-Host ""
    Write-Host "[DryRun] Codex へ渡すプロンプト:" -ForegroundColor Yellow
    Write-Host $prompt
    exit 0
}

# codex CLI の存在確認
$codexCmd = Get-Command codex -ErrorAction SilentlyContinue
if (-not $codexCmd) {
    throw "codex コマンドが見つかりません。普段 Codex を起動している PowerShell 環境で実行してください。"
}

# 出力先ディレクトリの確保（private/review_notes.md 固定）
$resolvedOutput = Join-Path $repoRoot $fixedOutputRelativePath
$outputDir = Split-Path -Parent $resolvedOutput
if (-not (Test-Path $outputDir)) {
    New-Item -ItemType Directory -Path $outputDir -Force | Out-Null
}

$tempMessageFile = [System.IO.Path]::GetTempFileName()
try {
    $codexArgs = @(
        "exec"
        "-s", "read-only"
        "-C", $repoRoot
        "-o", $tempMessageFile
    )
    if (-not [string]::IsNullOrWhiteSpace($Model)) {
        $codexArgs += @("-m", $Model)
    }
    if (-not [string]::IsNullOrWhiteSpace($ReasoningEffort)) {
        $codexArgs += @("-c", "model_reasoning_effort=$ReasoningEffort")
    }
    $codexArgs += "-"

    Write-Host "Codex (read-only) を実行中..." -ForegroundColor Cyan
    $prompt | & $codexCmd.Source @codexArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Codex の実行が終了コード $LASTEXITCODE で失敗しました。"
    }

    if (-not (Test-Path $tempMessageFile)) {
        throw "Codex の出力ファイルが生成されませんでした。"
    }
    $reviewBody = [System.IO.File]::ReadAllText($tempMessageFile, $utf8NoBom).Trim()
    if ([string]::IsNullOrWhiteSpace($reviewBody)) {
        throw "Codex から空のレビュー結果が返りました。"
    }

    $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $headerLines = @(
        "# Codex 日常レビュー結果"
        ""
        "- 実行日時: $timestamp"
        "- ブランチ: ``$currentBranch`` (``$headShort``)"
        "- 対象: $targetModeLabel"
    )
    if (-not [string]::IsNullOrWhiteSpace($Model)) {
        $headerLines += "- モデル: ``$Model``"
    }
    if (-not [string]::IsNullOrWhiteSpace($ReasoningEffort)) {
        $headerLines += "- 推論強度: ``$ReasoningEffort``"
    }
    $headerLines += @(
        ""
        "---"
        ""
    )
    $header = $headerLines -join "`n"

    [System.IO.File]::WriteAllText($resolvedOutput, $header + $reviewBody + "`n", $utf8NoBom)

    Write-Host ""
    Write-Host "=== レビュー結果（保存先: $fixedOutputRelativePath） ===" -ForegroundColor Green
    Write-Host $reviewBody
    Write-Host ""
    Write-Host "次の操作（Antigravity へそのまま送信できます）:" -ForegroundColor Cyan
    Write-Host "  $fixedOutputRelativePath を読んで、AWS 運用前提で【今直す / 後回し / 見送り】に仕分けてください。"
} finally {
    if (Test-Path $tempMessageFile) {
        Remove-Item -Path $tempMessageFile -Force -ErrorAction SilentlyContinue
    }
}
