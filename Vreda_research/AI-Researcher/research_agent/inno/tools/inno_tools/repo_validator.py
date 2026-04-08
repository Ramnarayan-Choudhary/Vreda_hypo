"""
repo_validator.py — Grounded GitHub repo verification + safe cloning.

Provides two tools registered with the InnoFlow tool system:

  verify_github_repo(repo_url) → JSON verdict before any clone attempt
  clone_repo(repo_url, env)    → validate + shallow clone + post-clone check

The prepare_agent must call verify_github_repo() before any git clone to
prevent hallucinated URLs, monorepo downloads, and non-Python repos.
"""

import json
import re
import os
from datetime import datetime, timezone
from typing import Optional

import requests

from research_agent.inno.registry import register_tool
from research_agent.inno.environment.docker_env import DockerEnv, with_env

try:
    from research_agent.constant import GITHUB_AI_TOKEN
except ImportError:
    GITHUB_AI_TOKEN = os.getenv("GITHUB_AI_TOKEN", "")

# ── Rejection thresholds (tune here, not in code) ─────────────────────────────
MAX_REPO_SIZE_KB   = 200_000   # 200 MB — reject monorepos
MAX_TOTAL_FILES    = 10_000    # post-clone: reject if too many files
MAX_AGE_YEARS      = 6         # warn (not reject) if last push > N years ago
REQUIRE_PYTHON     = True      # reject repos whose primary language isn't Python
                               # (None language = mixed/unknown → allowed)

# Repos that look legitimate but are huge monorepos never useful as references
MONOREPO_BLACKLIST = {
    "google/google-research",
    "google-research/google-research",
    "microsoft/DeepSpeed",
    "facebookresearch/fairseq",
    "pytorch/pytorch",
    "huggingface/transformers",
    "tensorflow/tensorflow",
    "keras-team/keras",
    "openai/openai-python",
}

# ── Internal helpers ──────────────────────────────────────────────────────────

def _parse_owner_repo(url: str) -> Optional[tuple]:
    """Extract (owner, repo) from a GitHub URL. Returns None if not parseable."""
    url = url.rstrip("/").rstrip(".git")
    # Matches https://github.com/owner/repo  or  github.com/owner/repo
    m = re.search(r"github\.com/([^/\s]+)/([^/\s]+)", url)
    if m:
        return m.group(1), m.group(2)
    return None


def _github_headers() -> dict:
    headers = {"Accept": "application/vnd.github.v3+json"}
    if GITHUB_AI_TOKEN:
        headers["Authorization"] = f"token {GITHUB_AI_TOKEN}"
    return headers


def _years_since(date_str: str) -> float:
    """Return years elapsed since an ISO 8601 date string."""
    try:
        dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        delta = datetime.now(timezone.utc) - dt
        return delta.days / 365.25
    except Exception:
        return 0.0


# ── Public tools ──────────────────────────────────────────────────────────────

@register_tool("verify_github_repo")
def verify_github_repo(repo_url: str) -> str:
    """
    Verify that a GitHub repository exists and is suitable for cloning.

    MUST be called before any git clone. Checks:
    - Repo actually exists (HTTP 200 from GitHub API)
    - Not a blacklisted monorepo
    - Not too large (> 200 MB)
    - Primary language is Python (or mixed/unknown)
    - Not unmaintained (warns if > 6 years since last push)

    Args:
        repo_url: Full GitHub URL, e.g. https://github.com/owner/repo

    Returns:
        JSON string with keys: exists, verdict (APPROVE/REJECT/WARN),
        reason, stars, size_kb, language, last_push_years_ago, clone_cmd
    """
    result = {
        "url": repo_url,
        "exists": False,
        "verdict": "REJECT",
        "reason": "",
        "stars": 0,
        "size_kb": 0,
        "language": None,
        "last_push_years_ago": None,
        "clone_cmd": None,
    }

    parsed = _parse_owner_repo(repo_url)
    if not parsed:
        result["reason"] = f"Cannot parse owner/repo from URL: {repo_url}"
        return json.dumps(result, indent=2)

    owner, repo = parsed
    full_name = f"{owner}/{repo}"

    # ── Blacklist check (fast, no API call needed) ────────────────────────────
    if full_name.lower() in {b.lower() for b in MONOREPO_BLACKLIST}:
        result["reason"] = (
            f"Blacklisted monorepo: {full_name}. "
            "Use 'pip install' for the relevant package instead."
        )
        return json.dumps(result, indent=2)

    # ── GitHub API call ───────────────────────────────────────────────────────
    api_url = f"https://api.github.com/repos/{owner}/{repo}"
    try:
        resp = requests.get(api_url, headers=_github_headers(), timeout=10)
    except requests.exceptions.RequestException as e:
        result["reason"] = f"Network error reaching GitHub API: {e}"
        return json.dumps(result, indent=2)

    if resp.status_code == 404:
        result["reason"] = (
            f"Repo not found (404): {full_name}. "
            "Do NOT guess alternative spellings — search for the correct URL instead."
        )
        return json.dumps(result, indent=2)

    if resp.status_code == 403:
        result["reason"] = "GitHub API rate limit hit. Wait before retrying."
        return json.dumps(result, indent=2)

    if resp.status_code != 200:
        result["reason"] = f"GitHub API returned {resp.status_code} for {full_name}"
        return json.dumps(result, indent=2)

    data = resp.json()
    result["exists"]   = True
    result["stars"]    = data.get("stargazers_count", 0)
    result["size_kb"]  = data.get("size", 0)
    result["language"] = data.get("language")
    pushed_at          = data.get("pushed_at", "")
    age_years          = _years_since(pushed_at) if pushed_at else 0
    result["last_push_years_ago"] = round(age_years, 1)

    # ── Rejection rules ───────────────────────────────────────────────────────
    if result["size_kb"] > MAX_REPO_SIZE_KB:
        result["verdict"] = "REJECT"
        result["reason"] = (
            f"Repo too large: {result['size_kb']:,} KB "
            f"(limit {MAX_REPO_SIZE_KB:,} KB). "
            "This is a monorepo — use pip install for the package instead."
        )
        return json.dumps(result, indent=2)

    if REQUIRE_PYTHON and result["language"] not in (None, "Python", "Jupyter Notebook"):
        result["verdict"] = "REJECT"
        result["reason"] = (
            f"Primary language is '{result['language']}', not Python. "
            "Only Python repos are useful as reference implementations."
        )
        return json.dumps(result, indent=2)

    # ── Warnings (APPROVE but flag) ───────────────────────────────────────────
    warnings = []
    if age_years > MAX_AGE_YEARS:
        warnings.append(
            f"Last push was {age_years:.1f} years ago — repo may be unmaintained."
        )
    if result["stars"] < 10:
        warnings.append(
            f"Only {result['stars']} stars — verify this is the official implementation."
        )

    # ── APPROVE ───────────────────────────────────────────────────────────────
    result["verdict"]   = "APPROVE"
    result["reason"]    = (
        f"Repo exists, language={result['language']}, "
        f"size={result['size_kb']:,} KB, stars={result['stars']}. "
        + (" WARNINGS: " + "; ".join(warnings) if warnings else "")
    )
    result["clone_cmd"] = (
        f"git clone --depth 1 --single-branch "
        f"https://github.com/{owner}/{repo}.git"
    )

    print(
        f"[verify_github_repo] {full_name} → {result['verdict']} "
        f"(size={result['size_kb']}KB, stars={result['stars']}, "
        f"lang={result['language']})"
    )
    return json.dumps(result, indent=2)


@register_tool("clone_repo")
def clone_repo(repo_url: str, env: DockerEnv) -> str:
    """
    Safely clone a GitHub repository with full validation.

    Runs verify_github_repo() first, then shallow-clones with --depth 1,
    then counts Python files and rejects repos with no Python code or too
    many total files (monorepo guards).

    Use this instead of execute_command('git clone ...') for ALL cloning.

    Args:
        repo_url: Full GitHub URL, e.g. https://github.com/owner/repo

    Returns:
        Success message with repo path, or rejection reason.
    """
    # ── Step 1: Verify ────────────────────────────────────────────────────────
    verification_json = verify_github_repo(repo_url)
    verification = json.loads(verification_json)

    if verification["verdict"] == "REJECT":
        return (
            f"[clone_repo] REJECTED {repo_url}: {verification['reason']}\n"
            "Do NOT retry this URL. Search for a different repo or use pip install."
        )

    # ── Step 2: Shallow clone ─────────────────────────────────────────────────
    clone_cmd = verification.get("clone_cmd")
    if not clone_cmd:
        parsed = _parse_owner_repo(repo_url)
        if not parsed:
            return f"[clone_repo] Cannot parse URL: {repo_url}"
        owner, repo = parsed
        clone_cmd = f"git clone --depth 1 --single-branch https://github.com/{owner}/{repo}.git"

    print(f"[clone_repo] Running: {clone_cmd}")
    clone_result = env.run_command(clone_cmd)

    if clone_result.get("status", 1) != 0:
        output = clone_result.get("result", "")
        return (
            f"[clone_repo] Clone failed for {repo_url}.\n"
            f"Error: {output}\n"
            "Do NOT retry the same URL. Try a different repo or pip install."
        )

    # ── Step 3: Determine repo dir name ──────────────────────────────────────
    parsed = _parse_owner_repo(repo_url)
    repo_name = parsed[1] if parsed else repo_url.rstrip("/").split("/")[-1].replace(".git", "")

    # ── Step 4: Post-clone file count checks ──────────────────────────────────
    # Count Python files
    py_count_result = env.run_command(
        f"find {repo_name} -name '*.py' 2>/dev/null | wc -l"
    )
    py_count = 0
    try:
        py_count = int(py_count_result.get("result", "0").strip().split()[-1])
    except (ValueError, IndexError):
        pass

    if py_count == 0:
        env.run_command(f"rm -rf {repo_name}")
        return (
            f"[clone_repo] REMOVED {repo_name}: zero Python files found. "
            "This repo has no Python code — not useful. Try a different repo."
        )

    # Count total files
    total_count_result = env.run_command(
        f"find {repo_name} -type f 2>/dev/null | wc -l"
    )
    total_count = 0
    try:
        total_count = int(total_count_result.get("result", "0").strip().split()[-1])
    except (ValueError, IndexError):
        pass

    if total_count > MAX_TOTAL_FILES:
        env.run_command(f"rm -rf {repo_name}")
        return (
            f"[clone_repo] REMOVED {repo_name}: {total_count:,} total files "
            f"(limit {MAX_TOTAL_FILES:,}). This is a monorepo — too large to be useful. "
            "Use pip install for the relevant package instead."
        )

    # ── Step 5: Success ────────────────────────────────────────────────────────
    msg = (
        f"[clone_repo] SUCCESS: {repo_name} "
        f"({py_count} Python files, {total_count} total files)\n"
        f"Repo path: /workplace/{repo_name}\n"
        f"Verdict was: {verification['reason']}"
    )
    print(msg)
    return msg
