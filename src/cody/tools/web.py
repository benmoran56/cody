from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from typing import Any

from .. import __version__
from ..runtime.cancel import AgentCancelled


DEFAULT_URL = "https://mcp.exa.ai/mcp"
PROTOCOL_VERSION = "2025-06-18"
MAX_OUTPUT_CHARS = 20_000
MAX_FETCH_CHARS = 20_000
MAX_URLS = 10
DEFAULT_FETCH_CHARS = 3_000
DEFAULT_RESULTS = 10
SEARCH_TIMEOUT = 60.0
FETCH_TIMEOUT = 120.0
GITHUB_API_TIMEOUT = 30.0
GITHUB_PER_PAGE = 30
GITHUB_BODY_EXCERPT = 240
GITHUB_SINGLE_BODY_EXCERPT = 1000

# Transient Exa failures (5xx, 429, timeouts, connection errors) are retried a
# bounded number of times with backoff. The Exa tools are read-only, so even a
# retry after a timeout cannot double-apply side effects.
RETRY_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = (1.0, 2.0)

# In-memory cache of successfully fetched pages, keyed by (url, maxCharacters).
# One process serves one session, so this is effectively a per-session cache.
# It is never persisted: page content can be sensitive and goes stale quickly.
FETCH_CACHE_MAX_ENTRIES = 64
_fetch_cache: OrderedDict[tuple[str, int], str] = OrderedDict()
_fetch_cache_lock = threading.Lock()

# Exa's web_fetch_exa formats each page as a "# <title>" line followed by a
# "URL: <url>" line, then the page text; failed URLs appear as
# "Error fetching <url>: <tag>" lines. web_search_exa separates results with
# "---" lines, each block starting with a "Title:" line.
_URL_HEADER_RE = re.compile(r"^URL:\s+(https?://\S+)\s*$")
# Same pattern, but MULTILINE so it can be searched within a multi-line section.
_URL_HEADER_SEARCH_RE = re.compile(r"^URL:\s+(https?://\S+)\s*$", re.MULTILINE)
_TITLE_LINE_RE = re.compile(r"^#\s")
_ERROR_HEADER_RE = re.compile(r"^Error fetching\s+(https?://\S+?)\s*:")
_SEARCH_TITLE_RE = re.compile(r"^Title:\s")
_SEARCH_SEPARATOR_RE = re.compile(r"^---\s*$")

# github.com/<owner>/<repo>/(pulls|issues|pull/<n>) — the kind segment is
# required, so plain repo/wiki URLs are not routed.
_GITHUB_ROUTE_RE = re.compile(
    r"^https://(?:www\.)?github\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)"
    r"/(?P<kind>pulls|issues|pull)(?:/(?P<number>\d+))?(?:[/?#].*)?$"
)


class WebError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class ExaMCPClient:
    """Minimal stdlib MCP-over-HTTP client for Exa's hosted server.

    The public endpoint serves `web_search_exa` and `web_fetch_exa` without an
    API key. An optional key (env `EXA_API_KEY`) is forwarded for higher limits.
    Sessions are created lazily on the first tool call and reused.
    """

    def __init__(
        self,
        url: str = DEFAULT_URL,
        *,
        api_key: str | None = None,
        timeout: float = SEARCH_TIMEOUT,
    ):
        self.url = url
        self.api_key = api_key if api_key is not None else os.environ.get("EXA_API_KEY", "")
        self.timeout = timeout
        self._session_id: str | None = None
        self._request_id = 0
        self._lock = threading.Lock()

    def _headers(self, session_id: str | None = None) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
            # Cloudflare rejects the default Python-urllib user agent (error 1010).
            "User-Agent": f"cody/{__version__} (MCP client)",
        }
        if session_id:
            headers["Mcp-Session-Id"] = session_id
        if self.api_key:
            headers["x-api-key"] = self.api_key
        return headers

    def _post(
        self,
        payload: dict[str, Any],
        *,
        session_id: str | None = None,
        timeout: float | None = None,
        cancel_token: Any = None,
    ) -> tuple[dict[str, str], str]:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=data,
            headers=self._headers(session_id),
            method="POST",
        )
        attempts = 0
        while True:
            try:
                with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                    body = response.read().decode("utf-8", "replace")
                    return {k.lower(): v for k, v in response.headers.items()}, body
            except urllib.error.HTTPError as error:
                if _is_retryable_status(error.code) and attempts + 1 < RETRY_ATTEMPTS:
                    _check_cancel(cancel_token)
                    time.sleep(_retry_backoff(attempts))
                    attempts += 1
                    continue
                body = ""
                try:
                    body = error.read().decode("utf-8", "replace")
                except Exception:
                    pass
                raise WebError(_http_error_message(error.code, body), status=error.code) from error
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                if attempts + 1 < RETRY_ATTEMPTS:
                    _check_cancel(cancel_token)
                    time.sleep(_retry_backoff(attempts))
                    attempts += 1
                    continue
                raise WebError(_network_error_message(error)) from error

    def _next_id(self) -> int:
        self._request_id += 1
        return self._request_id

    def _ensure_session(self, cancel_token: Any = None) -> str:
        if self._session_id:
            return self._session_id

        request_id = self._next_id()
        headers, body = self._post({
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "initialize",
            "params": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "cody", "version": __version__},
            },
        }, cancel_token=cancel_token)
        response = _decode_response(body, request_id)
        _raise_rpc_error(response)
        session_id = _header(headers, "mcp-session-id")
        if not session_id:
            raise WebError("Exa MCP did not return a session id")

        self._post(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            session_id=session_id,
            cancel_token=cancel_token,
        )
        self._session_id = session_id
        return session_id

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout: float | None = None,
        cancel_token: Any = None,
    ) -> str:
        with self._lock:
            _check_cancel(cancel_token)
            session_id = self._ensure_session(cancel_token)
            try:
                return self._call_tool(name, arguments, session_id, timeout, cancel_token=cancel_token)
            except WebError as error:
                if not _is_expired_session(error):
                    raise
                _check_cancel(cancel_token)
                self._session_id = None
                session_id = self._ensure_session(cancel_token)
                return self._call_tool(name, arguments, session_id, timeout, cancel_token=cancel_token)

    def _call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        session_id: str,
        timeout: float | None,
        cancel_token: Any = None,
    ) -> str:
        request_id = self._next_id()
        _, body = self._post(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            },
            session_id=session_id,
            timeout=timeout,
            cancel_token=cancel_token,
        )
        response = _decode_response(body, request_id)
        _raise_rpc_error(response)
        result = response.get("result")
        if not isinstance(result, dict):
            raise WebError(f"Exa MCP returned an unexpected response for {name}")

        parts = []
        for item in result.get("content") or []:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if text:
                    parts.append(str(text))
        text = "\n".join(parts).strip()
        if result.get("isError"):
            raise WebError(text or f"Exa tool {name} failed")
        if not text:
            raise WebError(f"Exa tool {name} returned no content")
        return text

    def search(
        self,
        query: str,
        objective: str,
        num_results: int = DEFAULT_RESULTS,
        *,
        cancel_token: Any = None,
    ) -> str:
        return self.call_tool(
            "web_search_exa",
            {"query": query, "objective": objective, "numResults": int(num_results)},
            timeout=SEARCH_TIMEOUT,
            cancel_token=cancel_token,
        )

    def fetch(
        self,
        urls: list[str],
        max_characters: int = DEFAULT_FETCH_CHARS,
        *,
        cancel_token: Any = None,
    ) -> str:
        return self.call_tool(
            "web_fetch_exa",
            {"urls": list(urls), "maxCharacters": int(max_characters)},
            timeout=FETCH_TIMEOUT,
            cancel_token=cancel_token,
        )


_default_lock = threading.Lock()
_default_client: ExaMCPClient | None = None


def default_client() -> ExaMCPClient:
    global _default_client
    with _default_lock:
        if _default_client is None:
            _default_client = ExaMCPClient()
        return _default_client


def web_search(
    query: str,
    objective: str,
    num_results: int = DEFAULT_RESULTS,
    *,
    cancel_token: Any = None,
) -> str:
    query = (query or "").strip()
    objective = (objective or "").strip()
    if not query:
        raise ValueError("query must not be empty")
    if not objective:
        raise ValueError("objective must not be empty")
    if not 1 <= num_results <= 10:
        raise ValueError("numResults must be between 1 and 10")
    _check_cancel(cancel_token)
    text = default_client().search(
        query,
        objective,
        num_results,
        cancel_token=cancel_token,
    )
    _check_cancel(cancel_token)
    return _cap_sectioned_output(text, _split_search_sections)


def web_fetch(
    urls: list[str],
    max_characters: int = DEFAULT_FETCH_CHARS,
    *,
    cancel_token: Any = None,
) -> str:
    if not urls:
        raise ValueError("urls must contain at least one URL")
    if len(urls) > MAX_URLS:
        raise ValueError(f"urls must contain at most {MAX_URLS} URLs")
    cleaned: list[str] = []
    for url in urls:
        value = (url or "").strip()
        if not value:
            raise ValueError("urls must not contain empty values")
        if not value.startswith(("http://", "https://")):
            raise ValueError(f"invalid URL: {value}")
        cleaned.append(value)
    if not 1 <= max_characters <= MAX_FETCH_CHARS:
        raise ValueError(f"maxCharacters must be between 1 and {MAX_FETCH_CHARS}")
    _check_cancel(cancel_token)
    text = _fetch_with_site_routes(cleaned, max_characters, cancel_token=cancel_token)
    _check_cancel(cancel_token)
    return _cap_sectioned_output(text, _split_fetch_sections)


def _fetch_with_site_routes(
    cleaned: list[str],
    max_characters: int,
    *,
    cancel_token: Any = None,
) -> str:
    """Fetch URLs, routing recognized sites to specialized handlers.

    Routed URLs (e.g. GitHub pull/issue pages) are fetched directly via the
    site's API; any URL whose specialized fetch fails falls back to the normal
    Exa path so the tool degrades gracefully instead of erroring. Sections are
    joined in the original URL order. Successfully fetched pages are cached in
    memory for the process lifetime, so repeat fetches skip the network.
    """
    sections: list[str | None] = [None] * len(cleaned)
    pending: list[tuple[int, str]] = []
    for i, url in enumerate(cleaned):
        cached = _fetch_cache_get(url, max_characters)
        if cached is not None:
            sections[i] = cached
            continue
        handler = _match_site_route(url)
        if handler is None:
            pending.append((i, url))
            continue
        _check_cancel(cancel_token)
        try:
            section = handler(url)
        except Exception:
            pending.append((i, url))
            continue
        sections[i] = section
        if section:
            _fetch_cache_put(url, max_characters, section)
    if not pending:
        return "\n\n".join(section for section in sections if section)
    text = default_client().fetch(
        [url for _, url in pending],
        max_characters,
        cancel_token=cancel_token,
    )
    _check_cancel(cancel_token)
    parts = _split_fetch_sections(text) or [text.strip()]
    used: set[int] = set()
    for part in parts:
        match = _URL_HEADER_SEARCH_RE.search(part)
        if not match:
            continue
        for i, url in pending:
            if sections[i] is None and match.group(1) == url:
                sections[i] = part
                used.add(id(part))
                _fetch_cache_put(url, max_characters, part)
                break
    # Anything the splitter could not map back to a URL is appended at the end
    # so no content is lost.
    for part in parts:
        if id(part) not in used:
            sections.append(part)
    return "\n\n".join(section for section in sections if section)


def _fetch_github(url: str) -> str:
    """Fetch a GitHub pulls/issues page via the REST API, compactly formatted.

    Raises on any failure (rate limit, network, unexpected shape) so the caller
    can fall back to the normal Exa path.
    """
    match = _GITHUB_ROUTE_RE.match(url)
    if match is None:  # guarded by the route table
        raise ValueError(f"not a GitHub route: {url}")
    owner = match.group("owner")
    repo = match.group("repo")
    kind = match.group("kind")
    number = match.group("number")
    base = f"https://api.github.com/repos/{owner}/{repo}"
    if number:
        endpoint = f"{base}/issues/{number}" if kind == "issues" else f"{base}/pulls/{number}"
        data = _github_api_get(endpoint)
        if not isinstance(data, dict):
            raise ValueError("unexpected GitHub API response")
        is_pr = kind in ("pulls", "pull") or "pull_request" in data
        return _format_github_item(data, url, is_pr)
    if kind == "pulls":
        data = _github_api_get(f"{base}/pulls?state=open&per_page={GITHUB_PER_PAGE}")
        label = "pull requests"
    else:
        data = _github_api_get(f"{base}/issues?state=open&per_page={GITHUB_PER_PAGE}")
        label = "issues"
    if not isinstance(data, list):
        raise ValueError("unexpected GitHub API response")
    if kind == "issues":
        # The issues endpoint also lists PRs; keep issues only.
        data = [item for item in data if isinstance(item, dict) and "pull_request" not in item]
    return _format_github_list(data, label, owner, repo, url)


# Site-specific fetch routing: URL pattern -> specialized handler. The mapping
# is the extension point; future sites (PyPI, Stack Overflow, ...) get new
# entries without touching the core fetch flow. Handlers raise on any failure
# so the caller can fall back to the normal Exa path.
_SITE_ROUTES: list[tuple[re.Pattern, Any]] = [
    (_GITHUB_ROUTE_RE, _fetch_github),
]


def _match_site_route(url: str):
    for pattern, handler in _SITE_ROUTES:
        if pattern.match(url):
            return handler
    return None


def _fetch_cache_get(url: str, max_characters: int) -> str | None:
    key = (url, max_characters)
    with _fetch_cache_lock:
        section = _fetch_cache.get(key)
        if section is not None:
            _fetch_cache.move_to_end(key)
        return section


def _fetch_cache_put(url: str, max_characters: int, section: str) -> None:
    key = (url, max_characters)
    with _fetch_cache_lock:
        _fetch_cache[key] = section
        _fetch_cache.move_to_end(key)
        while len(_fetch_cache) > FETCH_CACHE_MAX_ENTRIES:
            _fetch_cache.popitem(last=False)


def _clear_fetch_cache() -> None:
    """Drop all cached pages; keeps test runs isolated and long sessions fresh."""
    with _fetch_cache_lock:
        _fetch_cache.clear()


def _github_api_get(api_url: str) -> Any:
    request = urllib.request.Request(api_url, headers={
        "Accept": "application/vnd.github+json",
        "User-Agent": f"cody/{__version__}",
    })
    with urllib.request.urlopen(request, timeout=GITHUB_API_TIMEOUT) as response:
        return json.loads(response.read().decode("utf-8", "replace"))


def _format_github_list(items: list, label: str, owner: str, repo: str, url: str) -> str:
    lines = [f"# GitHub {label}: {owner}/{repo} (open)", f"URL: {url}", ""]
    if not items:
        lines.append(f"No open {label} found.")
        return "\n".join(lines)
    for item in items:
        lines.append(_format_github_row(item))
        excerpt = _body_excerpt(item.get("body"), GITHUB_BODY_EXCERPT)
        if excerpt:
            lines.append(f"  {excerpt}")
        lines.append("")
    if len(items) >= GITHUB_PER_PAGE:
        lines.append(f"(showing the first {GITHUB_PER_PAGE} open {label}; more may exist)")
    return "\n".join(lines).strip()


def _format_github_row(item: dict) -> str:
    title = _one_line(item.get("title")) or "(no title)"
    author = _github_author(item)
    created = str(item.get("created_at") or "")[:10]
    labels = _github_labels(item)
    suffix = f" [{', '.join(labels)}]" if labels else ""
    return f"#{item.get('number')} {title} ({author}, {created}){suffix}"


def _format_github_item(item: dict, url: str, is_pr: bool) -> str:
    title = _one_line(item.get("title")) or "(no title)"
    kind_label = "pull request" if is_pr else "issue"
    lines = [
        f"# GitHub {kind_label} #{item.get('number')}: {title}",
        f"URL: {url}",
        "",
        f"State: {item.get('state') or 'unknown'}",
        f"Author: {_github_author(item)}",
        f"Created: {item.get('created_at') or 'unknown'}",
        f"Updated: {item.get('updated_at') or 'unknown'}",
    ]
    labels = _github_labels(item)
    if labels:
        lines.append(f"Labels: {', '.join(labels)}")
    if is_pr:
        head = (item.get("head") or {}).get("ref")
        base = (item.get("base") or {}).get("ref")
        if head and base:
            lines.append(f"Branch: {head} -> {base}")
    excerpt = _body_excerpt(item.get("body"), GITHUB_SINGLE_BODY_EXCERPT)
    if excerpt:
        lines.extend(["", "Body:", excerpt])
    return "\n".join(lines)


def _github_author(item: dict) -> str:
    user = item.get("user")
    if isinstance(user, dict) and user.get("login"):
        return str(user["login"])
    return "unknown"


def _github_labels(item: dict) -> list[str]:
    labels = item.get("labels") or []
    return [str(l.get("name")) for l in labels if isinstance(l, dict) and l.get("name")]


def _one_line(value: Any, limit: int = 120) -> str:
    text = " ".join(str(value or "").split())
    if len(text) > limit:
        text = text[:limit].rstrip() + "..."
    return text


def _body_excerpt(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    if not text:
        return ""
    if len(text) > limit:
        text = text[:limit].rstrip() + "..."
    return text


def _cap_output(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return "(no content)"
    if len(text) > MAX_OUTPUT_CHARS:
        remaining = len(text) - MAX_OUTPUT_CHARS
        return text[:MAX_OUTPUT_CHARS] + f"\n... truncated ({remaining} more chars)"
    return text


def _cap_sectioned_output(text: str, splitter) -> str:
    """Cap output while keeping every per-URL section represented.

    When the response exceeds the output budget and ``splitter`` recognizes
    per-URL boundaries, the budget is distributed across sections and each
    section is truncated individually, so one large page cannot crowd out the
    others. Otherwise this falls back to global truncation.
    """
    text = (text or "").strip()
    if not text:
        return "(no content)"
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    sections = splitter(text)
    if not sections:
        return _cap_output(text)
    budget = MAX_OUTPUT_CHARS - (len(sections) - 1)  # room for join newlines
    shares = _distribute_budget([len(s) for s in sections], max(0, budget))
    parts = [_truncate_section(section, share) for section, share in zip(sections, shares)]
    return "\n".join(parts)


def _split_fetch_sections(text: str) -> list[str] | None:
    """Split Exa fetch output into per-URL sections.

    Returns None when the response has no recognizable per-URL boundaries so
    callers can fall back to global truncation.
    """
    lines = text.split("\n")
    starts: list[int] = []
    for i, line in enumerate(lines):
        if _URL_HEADER_RE.match(line):
            # The section header is the title line directly above the URL.
            start = i - 1 if i >= 1 and _TITLE_LINE_RE.match(lines[i - 1]) else i
            if not starts or start > starts[-1]:
                starts.append(start)
        elif _ERROR_HEADER_RE.match(line):
            if not starts or i > starts[-1]:
                starts.append(i)
    if len(starts) < 2:
        return None
    sections: list[str] = []
    for k, start in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(lines)
        section = "\n".join(lines[start:end]).strip()
        if section:
            sections.append(section)
    return sections or None


def _split_search_sections(text: str) -> list[str] | None:
    """Split Exa search output into per-result sections.

    Returns None when the response has no recognizable result boundaries so
    callers can fall back to global truncation.
    """
    lines = text.split("\n")
    starts: list[int] = []
    for i, line in enumerate(lines):
        if not _SEARCH_TITLE_RE.match(line):
            continue
        # A result block starts at the beginning or after a "---" separator.
        j = i - 1
        while j >= 0 and not lines[j].strip():
            j -= 1
        if j < 0 or _SEARCH_SEPARATOR_RE.match(lines[j]):
            starts.append(i)
    if len(starts) < 2:
        return None
    sections: list[str] = []
    for k, start in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(lines)
        section = "\n".join(lines[start:end]).strip()
        if section:
            sections.append(section)
    return sections or None


def _distribute_budget(lengths: list[int], budget: int) -> list[int]:
    """Split a char budget across sections, redistributing unused shares.

    Sections that need less than their fair share give the excess back to the
    sections that still need it, so small results are never padded and large
    results get whatever budget remains.
    """
    n = len(lengths)
    if n == 0:
        return []
    shares = [0] * n
    remaining = budget
    while remaining > 0:
        active = [i for i in range(n) if lengths[i] > shares[i]]
        if not active:
            break
        share = remaining // len(active)
        if share <= 0:
            # Dribble out the last chars to the sections that still need them.
            for i in sorted(active, key=lambda i: lengths[i] - shares[i], reverse=True):
                if remaining <= 0:
                    break
                shares[i] += 1
                remaining -= 1
            break
        for i in active:
            give = min(share, lengths[i] - shares[i])
            shares[i] += give
            remaining -= give
    return shares


def _truncate_section(section: str, limit: int) -> str:
    """Truncate one section to ``limit`` chars, keeping a note within budget."""
    section = section.rstrip("\n")
    if len(section) <= limit:
        return section
    remaining = len(section) - limit
    note = f"\n... truncated ({remaining} more chars)"
    if len(note) >= limit:
        return section[:limit]
    keep = limit - len(note)
    return section[:keep] + note


def _check_cancel(cancel_token: Any) -> None:
    if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
        raise AgentCancelled("Run cancelled")


def _header(headers: dict[str, str], name: str) -> str:
    return headers.get(name.lower(), "")


def _decode_response(body: str, request_id: int | None = None) -> dict[str, Any]:
    text = (body or "").strip()
    if not text:
        return {}

    candidates: list[dict[str, Any]] = []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            candidates.append(parsed)
    except json.JSONDecodeError:
        pass

    if not candidates:
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            raw = line[len("data:"):].strip()
            if not raw:
                continue
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                candidates.append(parsed)

    for candidate in candidates:
        if request_id is not None and candidate.get("id") != request_id:
            continue
        if "result" in candidate or "error" in candidate:
            return candidate
    for candidate in reversed(candidates):
        if "result" in candidate or "error" in candidate:
            return candidate
    return candidates[-1] if candidates else {}


def _raise_rpc_error(response: dict[str, Any]) -> None:
    error = response.get("error")
    if not error:
        return
    if isinstance(error, dict):
        message = str(error.get("message") or error)
    else:
        message = str(error)
    raise WebError(f"Exa MCP error: {message}")


def _is_expired_session(error: WebError) -> bool:
    if error.status == 404:
        return True
    return error.status in (400, 410) and "session" in str(error).lower()


def _network_error_message(error: Exception) -> str:
    reason = getattr(error, "reason", None) or error
    return f"Exa MCP request failed: {reason}"


def _is_retryable_status(code: int) -> bool:
    """Whether an HTTP status is worth retrying (server-side or rate limit)."""
    return code >= 500 or code == 429


def _retry_backoff(attempt: int) -> float:
    return RETRY_BACKOFF_SECONDS[min(attempt, len(RETRY_BACKOFF_SECONDS) - 1)]


def _http_error_message(status: int, body: str) -> str:
    detail = _body_detail(body)
    if status == 429:
        message = "Exa rate limit reached (HTTP 429). Try again shortly."
    elif status in (401, 403):
        message = (
            f"Exa rejected the request (HTTP {status}). "
            "The public tools normally need no key; retry later."
        )
    elif status == 404:
        message = "Exa MCP session expired (HTTP 404)."
    elif status >= 500:
        message = f"Exa MCP is unavailable (HTTP {status}). Try again later."
    else:
        message = f"Exa MCP request failed (HTTP {status})."
    if detail:
        message += f" {detail}"
    return message


def _body_detail(body: str) -> str:
    body = (body or "").strip()
    if not body:
        return ""
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        for key in ("detail", "message", "error", "title"):
            value = parsed.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()[:300]
    return body[:300]
