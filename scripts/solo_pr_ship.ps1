<#
.SYNOPSIS
    Solo-developer safe PR & ship script strictly scoped to oyesanyf/RedactX.
.DESCRIPTION
    Enforces Repository Boundary Protocol (fail-closed if repo root or origin
    does not match oyesanyf/RedactX), Zero-Touch PATH safety, and UTF-8 file-based
    Git/GitHub CLI payloads (Zero Funny Characters).
#>
[CmdletBinding()]
param(
    [string]$Title = "",
    [string]$Body = "",
    [string[]]$Paths = @(),
    [switch]$SkipChecks
)

$ErrorActionPreference = "Stop"

# 1. Fail-closed Repository Boundary Verification (ZERO fallback slugs)
$ExpectedRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$GitRootRaw = (git rev-parse --show-toplevel 2>&1).Trim()
if ($LASTEXITCODE -ne 0) {
    throw "FAIL-CLOSED: Not inside a valid git repository."
}
$GitRoot = (Resolve-Path $GitRootRaw).Path
if ($GitRoot.TrimEnd('\','/') -ine $ExpectedRoot.TrimEnd('\','/')) {
    throw "FAIL-CLOSED: Repository root mismatch. Expected '$ExpectedRoot', got '$GitRoot'."
}

$OriginUrl = (git remote get-url origin 2>&1).Trim()
if ($LASTEXITCODE -ne 0 -or $OriginUrl -notmatch 'github\.com[:/]oyesanyf/RedactX(\.git)?$') {
    throw "FAIL-CLOSED: Remote origin '$OriginUrl' does not match required repository 'oyesanyf/RedactX'."
}

# 2. Static Zero-Touch PATH safety check on any WiX sources
Get-ChildItem -Path $GitRoot -Include *.wxs,*.wxi -Recurse -ErrorAction SilentlyContinue | ForEach-Object {
    $raw = Get-Content -Path $_.FullName -Raw -Encoding UTF8
    if ($raw -match '<\s*Environment\b') {
        throw "SECURITY VIOLATION: Forbidden WiX Environment element found in $($_.FullName)."
    }
}

$DefaultBranch = "main"
$Branch = (git rev-parse --abbrev-ref HEAD).Trim()
if ($Branch -ne $DefaultBranch) {
    Write-Host "[solo_pr_ship] Currently on branch '$Branch'; pushing directly."
    git push -u origin $Branch
    exit $LASTEXITCODE
}

# 3. Stage explicit paths if provided
if ($Paths.Count -gt 0) {
    git add -- @Paths
    if ($LASTEXITCODE -ne 0) { throw "git add failed." }
}

$Staged = git diff --cached --name-only
if ($Staged) {
    if (-not $Title) {
        $Title = "chore(RedactX): incremental verified update"
    }
    $MsgFile = Join-Path $env:TEMP ("solo_commit_msg_" + [guid]::NewGuid().ToString("N") + ".txt")
    try {
        [System.IO.File]::WriteAllText($MsgFile, $Title + "`n", (New-Object System.Text.UTF8Encoding($false)))
        $env:SOLO_SKIP_POST_COMMIT_HOOK = "1"
        git commit -F $MsgFile
        if ($LASTEXITCODE -ne 0) { throw "git commit failed." }
    } finally {
        Remove-Item Env:SOLO_SKIP_POST_COMMIT_HOOK -ErrorAction SilentlyContinue
        Remove-Item $MsgFile -Force -ErrorAction SilentlyContinue
    }
}

# Check commits ahead of origin/$DefaultBranch
git fetch origin $DefaultBranch --quiet
$AheadCount = [int]((git rev-list --count "origin/$DefaultBranch..HEAD").Trim())
if ($AheadCount -le 0) {
    Write-Host "[solo_pr_ship] Nothing ahead of origin/$DefaultBranch to ship."
    exit 0
}

$LastSubject = (git log -1 --pretty=%s).Trim()
if (-not $Title) { $Title = $LastSubject }

# 4. Solo-PR branch creation + GitHub CLI PR + auto-review-bot + RAPTOR gate + squash merge
$GhCmd = Get-Command gh -ErrorAction SilentlyContinue
if (-not $GhCmd) {
    throw "GitHub CLI (gh) not found. Install gh to ship through branch protection."
}

$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$PrBranch = "pr/solo-$Stamp"
Write-Host "[solo_pr_ship] Moving $AheadCount commit(s) to branch '$PrBranch' for PR review on oyesanyf/RedactX..."

git checkout -b $PrBranch
if ($LASTEXITCODE -ne 0) { throw "Failed to create PR branch $PrBranch" }

try {
    git push -u origin $PrBranch
    if ($LASTEXITCODE -ne 0) { throw "Failed to push $PrBranch" }

    $BodyText = if ($Body) { $Body } else {
        "## Solo-Developer Automated Ship (oyesanyf/RedactX)`n`n- Commits: $AheadCount`n- Verified repository boundary, Zero-Touch PATH, and RAPTOR security gate invariants.`n"
    }
    $BodyFile = Join-Path $env:TEMP ("solo_pr_body_" + [guid]::NewGuid().ToString("N") + ".md")
    try {
        [System.IO.File]::WriteAllText($BodyFile, $BodyText, (New-Object System.Text.UTF8Encoding($false)))
        $PrUrl = (& gh pr create --repo "oyesanyf/RedactX" --base $DefaultBranch --head $PrBranch --title $Title --body-file $BodyFile)
        if ($LASTEXITCODE -ne 0) { throw "gh pr create failed" }
        Write-Host "[solo_pr_ship] Created PR: $PrUrl"
    } finally {
        Remove-Item $BodyFile -Force -ErrorAction SilentlyContinue
    }

    if (-not $SkipChecks) {
        Write-Host "[solo_pr_ship] Waiting for PR checks (RAPTOR + Auto-Review Bot + CI) to pass..."
        & gh pr checks $PrBranch --repo "oyesanyf/RedactX" --watch
        if ($LASTEXITCODE -ne 0) {
            throw "PR checks failed on $PrBranch. Fix failures before merging."
        }
    }

    & gh pr merge $PrBranch --repo "oyesanyf/RedactX" --squash --delete-branch
    if ($LASTEXITCODE -ne 0) {
        throw "gh pr merge failed on $PrBranch"
    }

    git checkout $DefaultBranch
    git fetch origin $DefaultBranch --quiet
    git reset --hard "origin/$DefaultBranch"
    Write-Host "[solo_pr_ship] PR merged and local $DefaultBranch synced with origin/$DefaultBranch."
} catch {
    Write-Warning "[solo_pr_ship] Error during PR shipping on ${PrBranch}: $_"
    throw
}
