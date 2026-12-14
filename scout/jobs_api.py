"""Jobs API clients: Adzuna first, JSearch (Google for Jobs) as a fallback.

Robustness lives here so the graph never sees a raw HTTP failure:
* retries with exponential backoff on timeouts, connection errors, 429 and 5xx
  (honouring Retry-After), no retries on auth/parameter errors;
* a minimum interval between calls to stay under the free-tier rate limit;
* a small on-disk response cache (default 6h) so reruns of the same request
  do not burn quota; cached responses are still real API data;
* a fallback source: when Adzuna is out of quota, down or not configured, the
  same search goes to JSearch, which serves Google for Jobs listings.
"""

from __future__ import annotations

import hashlib
import html
import json
import random
import re
import threading
import time
from typing import Any, Protocol
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from . import config

BASE_URL = "https://api.adzuna.com/v1/api/jobs"
FALLBACK_ON = {"auth", "rate_limited", "timeout", "server", "network"}
_TAG = re.compile(r"<[^>]+>")


class JobsAPIError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


class JobsClient(Protocol):
    def search(self, *, country: str, what: str, where: str = "", page: int = 1,
               max_days_old: int = 30, distance_km: int | None = None) -> dict[str, Any]: ...


def clean_text(value: Any) -> str:
    return html.unescape(_TAG.sub("", str(value or ""))).strip()


def _to_float(value: Any) -> float | None:
    try:
        f = float(value)
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None


def strip_tracking(url: str | None) -> str | None:
    """Drop utm_* parameters: Adzuna puts the caller's app id in utm_source, and briefs get shared."""
    if not url:
        return url
    parts = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not k.startswith("utm_")]
    return urlunsplit(parts._replace(query=urlencode(query)))


def normalise_posting(raw: dict[str, Any], country: str) -> dict[str, Any]:
    """Keep only the fields the agent uses, cleaned and typed."""
    loc = raw.get("location") or {}
    return {
        "id": str(raw.get("id")),
        "title": clean_text(raw.get("title")),
        "company": clean_text((raw.get("company") or {}).get("display_name")) or "Unknown employer",
        "location": clean_text(loc.get("display_name")),
        "area": loc.get("area") or [],
        "created": raw.get("created"),
        "salary_min": _to_float(raw.get("salary_min")),
        "salary_max": _to_float(raw.get("salary_max")),
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "contract_time": raw.get("contract_time"),
        "contract_type": raw.get("contract_type"),
        "category": (raw.get("category") or {}).get("label"),
        "description": clean_text(raw.get("description")),
        "url": strip_tracking(raw.get("redirect_url")),
        "country": country,
        "repost_count": 0,
        "source": "Adzuna",
    }


_PERIODS = {"HOUR": "hourly", "DAY": "daily", "WEEK": "weekly", "MONTH": "monthly", "YEAR": "annual"}


def normalise_jsearch(raw: dict[str, Any], country: str) -> dict[str, Any]:
    """Map a JSearch job onto the same fields as an Adzuna posting."""
    city, state = clean_text(raw.get("job_city")), clean_text(raw.get("job_state"))
    location = clean_text(raw.get("job_location")) or ", ".join(x for x in (city, state) if x)
    currency = (raw.get("job_salary_currency") or "").upper()
    local = config.ADZUNA_COUNTRIES.get(country, "")
    keep_pay = not currency or currency == local
    period = _PERIODS.get(str(raw.get("job_salary_period") or "").upper())
    return {
        "id": f"js-{raw.get('job_id')}",
        "title": clean_text(raw.get("job_title")),
        "company": clean_text(raw.get("employer_name")) or "Unknown employer",
        "location": location,
        "area": [x for x in (state, city) if x],
        "created": raw.get("job_posted_at_datetime_utc"),
        "salary_min": _to_float(raw.get("job_min_salary")) if keep_pay else None,
        "salary_max": _to_float(raw.get("job_max_salary")) if keep_pay else None,
        "salary_is_predicted": False,
        "salary_period": period if period in ("hourly", "daily", "monthly", "annual") else None,
        "contract_time": "full_time" if str(raw.get("job_employment_type") or "").upper() == "FULLTIME" else None,
        "contract_type": None,
        "category": None,
        "description": clean_text(raw.get("job_description")),
        "url": raw.get("job_apply_link") or raw.get("job_google_link"),
        "country": country,
        "repost_count": 0,
        "source": "JSearch",
    }


def _date_posted(max_days_old: int) -> str:
    for days, label in ((1, "today"), (3, "3days"), (7, "week"), (31, "month")):
        if max_days_old <= days:
            return label
    return "all"


class _HTTPClient:
    """Shared retry, throttle and cache logic. Subclasses set `name`."""

    name = "jobs API"

    def __init__(self, *, timeout: float = 20.0, max_attempts: int = 4,
                 min_interval: float = config.ADZUNA_MIN_INTERVAL,
                 cache_ttl_hours: float = config.ADZUNA_CACHE_TTL_HOURS):
        self.max_attempts = max_attempts
        self.min_interval = min_interval
        self.cache_ttl = cache_ttl_hours * 3600
        self.cache_dir = config.DATA_DIR / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._http = httpx.Client(timeout=timeout)
        self._lock = threading.Lock()
        self._last_call = 0.0

    def _cache_path(self, url: str, params: dict) -> Any:
        key = json.dumps([url, {k: v for k, v in params.items() if k not in ("app_id", "app_key")}], sort_keys=True)
        return self.cache_dir / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".json")

    def _cached(self, path) -> dict | None:
        if self.cache_ttl <= 0 or not path.exists():
            return None
        if time.time() - path.stat().st_mtime > self.cache_ttl:
            return None
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return None

    def _get(self, url: str, params: dict, headers: dict | None = None) -> dict:
        path = self._cache_path(url, params)
        if (hit := self._cached(path)) is not None:
            return hit
        last_error: JobsAPIError | None = None
        for attempt in range(1, self.max_attempts + 1):
            with self._lock:
                wait = self.min_interval - (time.monotonic() - self._last_call)
                if wait > 0:
                    time.sleep(wait)
                self._last_call = time.monotonic()
            try:
                resp = self._http.get(url, params=params, headers=headers)
            except httpx.TimeoutException as e:
                last_error = JobsAPIError("timeout", f"{self.name} timed out: {e}")
            except httpx.HTTPError as e:
                last_error = JobsAPIError("network", f"Network error calling {self.name}: {e}")
            else:
                if resp.status_code == 200:
                    try:
                        data = resp.json()
                    except ValueError:
                        last_error = JobsAPIError("server", f"{self.name} returned invalid JSON")
                    else:
                        path.write_text(json.dumps(data))
                        return data
                elif resp.status_code in (401, 403):
                    raise JobsAPIError("auth", f"{self.name} rejected the credentials (HTTP {resp.status_code})")
                elif resp.status_code == 400:
                    raise JobsAPIError("bad_request", f"{self.name} rejected the query: {resp.text[:200]}")
                elif resp.status_code == 429:
                    last_error = JobsAPIError("rate_limited", f"{self.name} rate limit hit (HTTP 429)")
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        time.sleep(min(int(retry_after), 30))
                        continue
                else:
                    last_error = JobsAPIError("server", f"{self.name} error HTTP {resp.status_code}")
            if attempt < self.max_attempts:
                time.sleep(min(2 ** attempt, 12) + random.random())
        assert last_error is not None
        raise last_error


class AdzunaClient(_HTTPClient):
    name = "Adzuna"

    def __init__(self, app_id: str, app_key: str, **kw):
        if not (app_id and app_key):
            raise JobsAPIError("auth", "ADZUNA_APP_ID / ADZUNA_APP_KEY are not set (see .env.example)")
        self.app_id, self.app_key = app_id, app_key
        super().__init__(**kw)

    def search(self, *, country: str, what: str, where: str = "", page: int = 1,
               max_days_old: int = 30, distance_km: int | None = None) -> dict[str, Any]:
        country = country.lower()
        if country not in config.ADZUNA_COUNTRIES:
            raise JobsAPIError("unsupported", f"Adzuna does not cover country '{country}'")
        params: dict[str, Any] = {
            "app_id": self.app_id, "app_key": self.app_key,
            "results_per_page": 50, "what": what, "max_days_old": max_days_old,
            "sort_by": "date", "content-type": "application/json",
        }
        if where:
            params["where"] = where
        if distance_km:
            params["distance"] = distance_km
        data = self._get(f"{BASE_URL}/{country}/search/{page}", params)
        results = data.get("results") or []
        return {
            "total": int(data.get("count") or 0),
            "postings": [normalise_posting(r, country) for r in results if r.get("id")],
            "source": "Adzuna",
        }


class JSearchClient(_HTTPClient):
    """Google for Jobs listings through JSearch on RapidAPI. It gives no market-wide total, so total is 0."""

    name = "JSearch"

    def __init__(self, api_key: str, **kw):
        if not api_key:
            raise JobsAPIError("auth", "JSEARCH_API_KEY is not set (see .env.example)")
        self.headers = {"X-RapidAPI-Key": api_key, "X-RapidAPI-Host": config.JSEARCH_HOST}
        super().__init__(**kw)

    def search(self, *, country: str, what: str, where: str = "", page: int = 1,
               max_days_old: int = 30, distance_km: int | None = None) -> dict[str, Any]:
        country = country.lower()
        params = {"query": f"{what} in {where}" if where else what, "page": page, "num_pages": 1,
                  "country": country, "date_posted": _date_posted(max_days_old)}
        data = self._get(f"https://{config.JSEARCH_HOST}/search-v2", params, self.headers)
        if str(data.get("status", "OK")).upper() != "OK":
            raise JobsAPIError("server", f"JSearch returned status {data.get('status')}")
        body = data.get("data") or []
        results = body.get("jobs") or [] if isinstance(body, dict) else body
        return {"total": 0, "source": "JSearch",
                "postings": [normalise_jsearch(r, country) for r in results if r.get("job_id")]}


class FallbackClient:
    """Try the primary source; on quota, auth, timeout or server errors, ask the fallback."""

    def __init__(self, primary: JobsClient, fallback: JobsClient):
        self.primary, self.fallback = primary, fallback

    def search(self, **kw) -> dict[str, Any]:
        try:
            return self.primary.search(**kw)
        except JobsAPIError as e:
            if e.kind not in FALLBACK_ON:
                raise
            res = self.fallback.search(**kw)
            return {**res, "fallback_reason": f"{e.kind}: {e}"}


_client: JobsClient | None = None


def build_client() -> JobsClient:
    clients: list[JobsClient] = []
    if config.ADZUNA_APP_ID and config.ADZUNA_APP_KEY:
        clients.append(AdzunaClient(config.ADZUNA_APP_ID, config.ADZUNA_APP_KEY))
    if config.JSEARCH_API_KEY:
        clients.append(JSearchClient(config.JSEARCH_API_KEY))
    if not clients:
        raise JobsAPIError("auth", "No jobs API is configured: set ADZUNA_APP_ID/ADZUNA_APP_KEY or JSEARCH_API_KEY")
    return clients[0] if len(clients) == 1 else FallbackClient(clients[0], clients[1])


def get_client() -> JobsClient:
    global _client
    if _client is None:
        _client = build_client()
    return _client


def set_client(client: JobsClient | None) -> None:
    """Swap the client (tests use a fake one)."""
    global _client
    _client = client
