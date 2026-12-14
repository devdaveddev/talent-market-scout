"""The jobs API exposed to the model as a LangChain tool.

response_format="content_and_artifact" splits the result in two:
* content  -> a short text summary the MODEL reads (counts, common titles), so it
              can judge yield and decide the next query without its context
              filling up with raw ads;
* artifact -> the full normalised postings, which the graph's tools node puts
              into state. The model never sees them.
"""

from __future__ import annotations

from collections import Counter

from langchain_core.tools import tool

from .config import ADZUNA_COUNTRIES
from .jobs_api import JobsAPIError, get_client


@tool(response_format="content_and_artifact")
def search_jobs(what: str, country: str, where: str = "", max_days_old: int = 30,
                page: int = 1, distance_km: int = 0) -> tuple[str, dict]:
    """Search live job postings (Adzuna, with JSearch / Google for Jobs as a fallback). Returns up to 50 postings per call.

    Args:
        what: Job title or keywords, e.g. "data analyst". One title per call works best.
        country: Two-letter Adzuna country code, e.g. "in", "us", "gb".
        where: City or region, e.g. "Bangalore" or "Texas". Empty string = whole country.
        max_days_old: Only postings from the last N days (1-365).
        page: Results page, 1 for the first 50, 2 for the next 50, and so on (max 10).
        distance_km: Optional radius around `where` in km; 0 to leave Adzuna's default.
    """
    country = (country or "").lower().strip()
    if country not in ADZUNA_COUNTRIES:
        return (f"ERROR (unsupported): country '{country}' is not covered. "
                f"Use one of: {', '.join(sorted(ADZUNA_COUNTRIES))}."), {"postings": [], "total": 0}
    page = max(1, min(int(page), 10))
    max_days_old = max(1, min(int(max_days_old), 365))
    query = {"what": what, "where": where, "country": country, "page": page, "max_days_old": max_days_old}
    try:
        res = get_client().search(country=country, what=what, where=where, page=page,
                                  max_days_old=max_days_old, distance_km=distance_km or None)
    except JobsAPIError as e:
        hint = {
            "rate_limited": "The API is rate limiting; make fewer calls or stop if you have enough.",
            "timeout": "The API timed out after retries; try once more or stop.",
            "auth": "Credentials are invalid; stop searching.",
            "bad_request": "Simplify the query text.",
        }.get(e.kind, "Try a different query or stop.")
        return f"ERROR ({e.kind}): {e}. {hint}", {"postings": [], "total": 0, "error": e.kind, "query": query}

    postings = res["postings"]
    source = res.get("source", "Adzuna")
    common = ", ".join(f"{t} ({n})" for t, n in Counter(p["title"] for p in postings).most_common(6))
    content = (f"'{what}' in {where or country.upper()} (page {page}, last {max_days_old} days): "
               f"{len(postings)} postings returned from {source}"
               + (f"; {res['total']} matching ads in total." if res["total"] else ".")
               + (f" Most common titles: {common}." if common else " No results."))
    artifact = {"postings": postings, "total": res["total"], "query": query, "source": source}
    if res.get("fallback_reason"):
        artifact["fallback_reason"] = res["fallback_reason"]
    return content, artifact
