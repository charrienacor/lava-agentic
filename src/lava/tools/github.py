"""GitHub: github_repo — create, get, list, fork, delete via the API.

Stdlib urllib against api.github.com;
the token comes from GITHUB_TOKEN (or LAVA_GITHUB_TOKEN — never a
hard-coded value, never echoed back in results).

No-fake-credentials policy, same as Google Sign-In: without a token,
every call fails with a clean setup message instead of pretending an
anonymous API grants write ops (it does not — and anonymous rate limits
are 60/hour, unusable). Ops never return the token; the response body's
sensitive fields are not filtered because the API returns none — but
the Authorization header is built per-request and never logged.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from lava.tools.registry import Param, Tool, ToolContext, ToolResult
from lava.utils import get_logger

log = get_logger("lava.tools.github")

_API = "https://api.github.com"
_TIMEOUT_S = 20


def _token() -> str | None:
    # env first, then .env (config.py's seam — the same precedence the
    # rest of the stack resolves keys with)
    from lava.config import env_or_dotenv
    return env_or_dotenv("GITHUB_TOKEN", "LAVA_GITHUB_TOKEN") or None


def _call(method: str, path: str, token: str, body: dict | None = None):
    url = path if path.startswith("http") else _API + path
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as resp:
            payload = resp.read(1 << 20)
            return resp.status, json.loads(payload) if payload else {}
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read(4096) or b"{}")
        except (ValueError, OSError):
            detail = {}
        return exc.code, detail
    except (OSError, urllib.error.URLError) as exc:
        return 0, {"message": f"network unavailable: {exc}"}


def _slim(repo: dict) -> dict:
    """The fields an answer actually cites; keeps results readable.
    License included: research asks live on it ('what license is
    scikit-learn under?') — the API returns it as {spdx_id, name}."""
    if not isinstance(repo, dict):
        return {}
    lic = repo.get("license") or {}
    return {
        "full_name": repo.get("full_name"),
        "url": repo.get("html_url"),
        "description": repo.get("description"),
        "homepage": repo.get("homepage"),
        "language": repo.get("language"),
        "license": lic.get("spdx_id") or lic.get("name"),
        "stars": repo.get("stargazers_count"),
        "forks": repo.get("forks_count"),
        "private": repo.get("private"),
        "default_branch": repo.get("default_branch"),
        "updated_at": repo.get("updated_at"),
    }


def _run_github_repo(args: dict, ctx: ToolContext) -> ToolResult:
    token = _token()
    op = args["op"]
    repo = (args["repo"] or "").strip().strip("/")
    needs_repo = op in ("get", "fork", "delete", "create")
    if needs_repo and not repo:
        return ToolResult("github_repo", False,
                          {"error": f"{op} needs a repo (owner/name)"},
                          f"{op} needs owner/name")
    if not token:
        return ToolResult(
            "github_repo", False,
            {"error": "no GitHub token: set GITHUB_TOKEN to enable the "
                      "GitHub API (read ops then use it for the 5000/h "
                      "limit too; anonymous calls are rate-limited to "
                      "60/h)", "setup": "export GITHUB_TOKEN=ghp_..."},
            "no GITHUB_TOKEN configured")
    if op == "list":
        owner = (args["owner"] or "").strip()
        path = f"/users/{owner}/repos?per_page=30&sort=updated" if owner \
            else f"/user/repos?per_page=30&sort=updated"
        status, data = _call("GET", path, token)
        if status != 200:
            return ToolResult("github_repo", False,
                              {"error": f"HTTP {status}: {data.get('message', '')}",
                               "status": status},
                              f"list failed: HTTP {status}")
        repos = [_slim(r) for r in data] if isinstance(data, list) else []
        return ToolResult("github_repo", True,
                          {"repos": repos, "count": len(repos)},
                          summary=f"listed {len(repos)} repo(s)")
    if op == "get":
        status, data = _call("GET", f"/repos/{repo}", token)
        if status != 200:
            return ToolResult("github_repo", False,
                              {"error": f"HTTP {status}: {data.get('message', '')}"},
                              f"get {repo}: HTTP {status}")
        return ToolResult("github_repo", True, {"repo": _slim(data)},
                          summary=f"{repo}: {data.get('stargazers_count', 0)} stars")
    if op == "create":
        name = repo.split("/")[-1]
        status, data = _call("POST", "/user/repos", token, {
            "name": name,
            "description": args["description"] or "",
            "private": bool(args["private"]),
            "auto_init": False,
        })
        if status not in (200, 201):
            return ToolResult("github_repo", False,
                              {"error": f"HTTP {status}: {data.get('message', '')}",
                               "status": status},
                              f"create failed: HTTP {status}")
        return ToolResult("github_repo", True,
                          {"repo": _slim(data), "created": True},
                          summary=f"created {data.get('full_name', name)}")
    if op == "fork":
        status, data = _call("POST", f"/repos/{repo}/forks", token, {})
        if status not in (200, 202):
            return ToolResult("github_repo", False,
                              {"error": f"HTTP {status}: {data.get('message', '')}"},
                              f"fork failed: HTTP {status}")
        return ToolResult("github_repo", True, {"repo": _slim(data), "forked": True},
                          summary=f"forked to {data.get('full_name', repo)}")
    if op == "delete":
        # deleting needs the delete_repo scope: fail with the API's own
        # message when the token lacks it, never fake success
        status, data = _call("DELETE", f"/repos/{repo}", token)
        if status not in (202, 204):
            return ToolResult("github_repo", False,
                              {"error": f"HTTP {status}: {data.get('message', '')}",
                               "hint": "needs a token with delete_repo scope"},
                              f"delete failed: HTTP {status}")
        return ToolResult("github_repo", True, {"deleted": repo},
                          summary=f"deleted {repo}")
    return ToolResult("github_repo", False, {"error": f"unknown op: {op}"},
                      f"unknown op: {op}")


def register(registry) -> None:
    registry.register(Tool(
        "github_repo", "read public repo metadata (license, language, "
        "stars, description, homepage) with op=get — the research path "
        "for 'which license, who maintains it' asks — and create, list, "
        "fork, delete via the GitHub API", [
            Param("op", "string", True, "get", "get | list | create | fork | delete"),
            Param("repo", "string", False, None,
                  "owner/name (get, create, fork, delete)"),
            Param("owner", "string", False, None,
                  "whose repos to list (default: the token's user)"),
            Param("description", "string", False, "", "create: repo description"),
            Param("private", "boolean", False, False, "create: private repo"),
        ], _run_github_repo, group="github"))
