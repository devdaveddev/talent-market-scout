"""Deterministic market analytics.

Design rule: the LLM reads and judges single postings (is it relevant, which
skills, which seniority); Python does every count, percentile and threshold.
That makes each number in the brief reproducible from the postings and lets
each insight carry the ids of the postings behind it.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from . import config
from .skills import count_skills

# ------------------------------------------------------------------ text helpers

_SENIORITY_WORDS = {
    "senior", "sr", "junior", "jr", "lead", "principal", "staff", "head", "associate", "assistant",
    "intern", "internship", "trainee", "graduate", "entry", "level", "mid", "i", "ii", "iii", "iv",
    "1", "2", "3", "4",
}
_STOP = {"and", "or", "of", "the", "a", "an", "to", "for", "in", "at", "with", "&", "-", "/"}
_EXPAND = {"dev": "developer", "eng": "engineer", "engr": "engineer", "mgr": "manager", "swe": "software",
           "analyst": "analyst", "analytics": "analytics", "bi": "business intelligence"}


def tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9+#.]+", (text or "").lower())
    out: set[str] = set()
    for w in words:
        w = w.strip(".")
        w = _EXPAND.get(w, w)
        for part in w.split():
            if part and part not in _STOP and part not in _SENIORITY_WORDS:
                out.add(part)
    return out


def title_relevance(title: str, variants: list[str], excludes: list[str]) -> float:
    """Share of a title variant's words found in the posting title (best variant).

    Seniority words are ignored on both sides, so 'Senior Data Analyst' fully
    matches 'Data Analyst'. Any exclude term (e.g. 'civil') zeroes the score.
    """
    t = tokens(title)
    if not t:
        return 0.0
    for ex in excludes:
        ex_tokens = tokens(ex)
        if ex_tokens and ex_tokens <= t:
            return 0.0
    best = 0.0
    for v in variants:
        vt = tokens(v)
        if vt:
            best = max(best, len(vt & t) / len(vt))
    return best


RELEVANCE_THRESHOLD = 0.6


def normalise_company(name: str) -> str:
    s = (name or "").lower()
    s = re.sub(r"\b(private|pvt|ltd|limited|llc|inc|corp|corporation|plc|gmbh|co|company|india|technologies|technology|solutions)\b\.?", " ", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip() or (name or "").lower()


def clean_title(title: str) -> str:
    """'Sr. Data Analyst (Remote) - Gurgaon' -> 'Data Analyst' (for title recommendations)."""
    t = re.sub(r"\(.*?\)|\[.*?\]", " ", title or "")
    t = re.split(r"\s[-–|/]\s|,", t)[0]
    words = [w for w in re.findall(r"[A-Za-z0-9+#.&]+", t) if w.lower().strip(".") not in _SENIORITY_WORDS]
    return " ".join(w if w.isupper() else w.capitalize() for w in words).strip()


# ------------------------------------------------------------------ dedupe

def fingerprint(p: dict) -> str:
    # seniority words are kept: a senior and a junior opening at one employer are two jobs
    city = (p.get("location") or "").split(",")[0].strip().lower()
    title = " ".join(re.findall(r"[a-z0-9+#]+", (p.get("title") or "").lower()))
    return f"{title}|{normalise_company(p.get('company', ''))}|{city}"


def merge_postings(postings: dict[str, dict], fingerprints: dict[str, str],
                   incoming: list[dict], source_query: str) -> tuple[int, int]:
    """Add incoming postings in place. Returns (added, duplicates).

    Two layers: same Adzuna id (the same ad seen via two queries), then same
    title+employer+city fingerprint (the same job re-posted or syndicated).
    A fingerprint hit bumps `repost_count` on the posting we kept; repeated
    reposting is used later as a hard-to-fill signal.
    """
    added = dups = 0
    for p in incoming:
        pid = p["id"]
        if pid in postings:
            dups += 1
            continue
        fp = fingerprint(p)
        if fp in fingerprints and fingerprints[fp] in postings:
            postings[fingerprints[fp]]["repost_count"] += 1
            dups += 1
            continue
        p = dict(p, source_query=source_query)
        postings[pid] = p
        fingerprints[fp] = pid
        added += 1
    return added, dups


# ------------------------------------------------------------------ dates

def parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def age_days(created: str | None, now: datetime) -> float | None:
    d = parse_date(created)
    if d is None:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return max(0.0, (now - d).total_seconds() / 86400)


# ------------------------------------------------------------------ salary

_HOURLY = re.compile(r"(per|an|/)\s*(hour|hr)\b|hourly|p/h\b", re.I)
_DAILY = re.compile(r"(per|a|/)\s*day\b|daily rate|day rate|p/d\b", re.I)
_MONTHLY = re.compile(r"(per|a|/)\s*month\b|monthly|p\.?m\.?\b|/mo\b", re.I)
_ANNUAL = re.compile(r"(per|an|/)\s*(annum|year|yr)\b|annual|p\.?a\.?\b|\blpa\b|ctc", re.I)


def annualise(posting: dict, llm_period: str | None, currency: str) -> tuple[float, str] | None:
    """Return (annual value in local currency, period detected) or None.

    Order of evidence: explicit words in the ad text > the LLM's reading of the
    ad > magnitude caps for the currency > default annual (Adzuna's convention).
    Adzuna's *predicted* salaries are excluded: they are a model estimate, not
    something the employer published.
    """
    if posting.get("salary_is_predicted"):
        return None
    lo, hi = posting.get("salary_min"), posting.get("salary_max")
    if not lo and not hi:
        return None
    value = (lo + hi) / 2 if lo and hi else (lo or hi)
    text = f"{posting.get('title', '')} {posting.get('description', '')}"
    if _HOURLY.search(text):
        period = "hourly"
    elif _DAILY.search(text):
        period = "daily"
    elif _MONTHLY.search(text):
        period = "monthly"
    elif _ANNUAL.search(text):
        period = "annual"
    elif llm_period in ("hourly", "daily", "monthly", "annual"):
        period = llm_period
    else:
        hourly_max, monthly_max = config.PAY_CAPS.get(currency, (200, 12_000))
        period = "hourly" if value < hourly_max else "monthly" if value < monthly_max else "annual"
    # a value too large for the stated period means the label is wrong: trust the number
    hourly_max, monthly_max = config.PAY_CAPS.get(currency, (200, 12_000))
    if period == "hourly" and value >= hourly_max * 4:
        period = "annual"
    if period == "monthly" and value >= monthly_max * 4:
        period = "annual"
    factor = {"hourly": config.HOURS_PER_YEAR, "daily": config.DAYS_PER_YEAR, "monthly": 12, "annual": 1}[period]
    annual = value * factor
    usd = annual * config.FX_TO_USD.get(currency, 1.0)
    lo_ok, hi_ok = config.PLAUSIBLE_ANNUAL_USD
    if not lo_ok <= usd <= hi_ok:
        return None
    return annual, period


def convert(amount: float, src: str, dst: str) -> float:
    if src == dst:
        return amount
    return amount * config.FX_TO_USD[src] / config.FX_TO_USD[dst]


def nice_round(v: float) -> float:
    """Round to 3 significant figures so a band reads like a band, not a sum."""
    if v <= 0:
        return 0
    digits = int(math.floor(math.log10(v))) - 2
    return float(round(v, -digits)) if digits > 0 else round(v, 0)


def quartiles(values: list[float]) -> tuple[float, float, float]:
    if len(values) == 1:
        return values[0], values[0], values[0]
    q = statistics.quantiles(values, n=4, method="inclusive")
    return q[0], statistics.median(values), q[2]


# ------------------------------------------------------------------ confidence

def wilson_halfwidth(k: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 1.0
    p = k / n
    denom = 1 + z * z / n
    return z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom


def proportion_confidence(k: int, n: int) -> tuple[str, str]:
    hw = wilson_halfwidth(k, n)
    reason = f"{k}/{n} postings; 95% interval ±{hw * 100:.0f} pts"
    if n >= config.CONF_MIN_N_HIGH and hw <= config.CONF_PROPORTION_HIGH:
        return "High", reason
    if n >= config.CONF_MIN_N_MEDIUM and hw <= config.CONF_PROPORTION_MEDIUM:
        return "Medium", reason
    return "Low", reason


def count_confidence(n: int) -> tuple[str, str]:
    if n >= 50:
        return "High", f"{n} relevant postings"
    if n >= 15:
        return "Medium", f"only {n} relevant postings"
    return "Low", f"only {n} relevant postings; directional"


def salary_confidence(n: int, p25: float, median: float, p75: float) -> tuple[str, str]:
    rel_iqr = (p75 - p25) / median if median else 9.9
    reason = f"{n} postings with published pay; spread (IQR/median) {rel_iqr:.2f}"
    if n >= config.CONF_MIN_N_HIGH and rel_iqr <= config.CONF_SALARY_MAX_REL_IQR:
        return "High", reason
    if n >= config.CONF_MIN_N_MEDIUM:
        return "Medium", reason
    return "Low", reason


# ------------------------------------------------------------------ outlook

def hiring_outlook(n: int, share_fresh: float, distinct_employers: int, repost_share: float,
                   market_total: int, shortfall: bool) -> dict[str, Any]:
    """Demand-side 'market tension' score in [0, 1].

    Adzuna shows demand (ads), not supply (candidates), so this is a proxy:
    fresh ads, many different employers competing, and jobs re-posted because
    they did not fill all push the score up. Thin markets (still too few
    postings after broadening) are read as specialist roles: Hard to fill,
    flagged low-evidence.
    """
    signals = {
        "freshness": round(share_fresh, 3),
        "breadth": round(min(1.0, distinct_employers / n), 3) if n else 0.0,
        "repost": round(min(1.0, repost_share * 2), 3),
        "volume": round(min(1.0, math.log10(1 + market_total) / math.log10(1 + config.VOLUME_SATURATION)), 3),
    }
    score = round(sum(config.OUTLOOK_WEIGHTS[k] * v for k, v in signals.items()), 3)
    low_evidence = n < config.CONF_MIN_N_MEDIUM * 2
    if shortfall and n < config.CONF_MIN_N_MEDIUM:
        rating = "Hard to fill"
    elif score < config.OUTLOOK_BANDS[0]:
        rating = "Favourable"
    elif score < config.OUTLOOK_BANDS[1]:
        rating = "Competitive"
    else:
        rating = "Hard to fill"
    return {"rating": rating, "score": score, "signals": signals, "low_evidence": low_evidence}


# ------------------------------------------------------------------ facts

def _share(k: int, n: int) -> float:
    return round(k / n, 3) if n else 0.0


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def build_facts(*, postings: dict[str, dict], relevant_ids: list[str], extractions: list[dict],
                request: dict, plan: dict, market_totals: dict[str, int], target_currency: str,
                shortfall: bool, now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    country = (plan or {}).get("country_code") or request.get("country_code") or ""
    local_ccy = config.ADZUNA_COUNTRIES.get(country, target_currency or "USD")
    target_ccy = target_currency if target_currency in config.FX_TO_USD else local_ccy
    assumptions: list[str] = []
    warnings: list[str] = []

    ex_by_id = {e["posting_id"]: e for e in extractions if e.get("posting_id")}
    llm_rejected = [pid for pid in relevant_ids if ex_by_id.get(pid, {}).get("relevant") is False]
    pool = [postings[pid] for pid in relevant_ids if pid in postings and pid not in set(llm_rejected)]
    n = len(pool)
    extracted = [p for p in pool if p["id"] in ex_by_id]
    if relevant_ids and len(extracted) < n:
        warnings.append(f"Skill/seniority extraction is missing for {n - len(extracted)} of {n} postings "
                        "(an analysis batch failed); those postings still count for volume and pay.")

    cards: list[dict] = []

    def card(cid, dimension, metric, statement, support, conf, ids, **values):
        cards.append({"id": cid, "dimension": dimension, "metric": metric, "fallback_statement": statement,
                      "supporting_postings": support, "confidence": conf[0], "confidence_reason": conf[1],
                      "evidence_posting_ids": ids[:8], "values": values})

    # ---- demand & volume
    market_total = max(market_totals.values()) if market_totals else 0
    ages = [(p["id"], age_days(p.get("created"), now)) for p in pool]
    dated = [(pid, a) for pid, a in ages if a is not None]
    fresh_ids = [pid for pid, a in dated if a <= 14]
    share_fresh = _share(len(fresh_ids), len(dated))
    median_age = round(statistics.median([a for _, a in dated]), 1) if dated else None
    employers: Counter = Counter()
    display_employer: dict[str, str] = {}
    employer_ids: dict[str, list[str]] = {}
    for p in pool:
        key = normalise_company(p["company"])
        employers[key] += 1
        display_employer.setdefault(key, p["company"])
        employer_ids.setdefault(key, []).append(p["id"])
    top_emp = [{"employer": display_employer[k], "postings": c} for k, c in employers.most_common(5)]
    top5_share = _share(sum(c for _, c in employers.most_common(5)), n)
    reposted = [p["id"] for p in pool if p.get("repost_count", 0) > 0]
    repost_share = _share(len(reposted), n)

    card("D1", "demand", "relevant_postings",
         f"{n} relevant postings were found in the last {plan.get('max_days_old', 30)} days"
         + (f"; Adzuna lists about {market_total} ads for the main search overall." if market_total else "."),
         n, count_confidence(n), [p["id"] for p in pool], relevant_postings=n, market_total=market_total,
         window_days=plan.get("max_days_old", 30))
    if dated:
        card("D2", "demand", "recency",
             f"{_pct(share_fresh)} of postings ({len(fresh_ids)}) were posted in the last 14 days; median age {median_age} days.",
             len(dated), proportion_confidence(len(fresh_ids), len(dated)), fresh_ids,
             share_last_14_days=share_fresh, posted_last_14_days=len(fresh_ids), median_age_days=median_age)
    if top_emp:
        lead = top_emp[0]
        card("D3", "demand", "top_employers",
             f"{len(employers)} different employers are hiring; the top 5 account for {_pct(top5_share)} of postings, "
             f"led by {lead['employer']} ({lead['postings']}).",
             n, count_confidence(n), employer_ids[employers.most_common(1)[0][0]],
             distinct_employers=len(employers), top5_share=top5_share, top_employers=top_emp)

    # ---- compensation
    salary_points: list[tuple[str, float]] = []
    periods: Counter = Counter()
    predicted = sum(1 for p in pool if p.get("salary_is_predicted"))
    for p in pool:
        res = annualise(p, ex_by_id.get(p["id"], {}).get("pay_period"), local_ccy)
        if res:
            salary_points.append((p["id"], convert(res[0], local_ccy, target_ccy)))
            periods[res[1]] += 1
    k_pay = len(salary_points)
    disclosure = _share(k_pay, n)
    comp: dict[str, Any] = {"currency": target_ccy, "period": "annual", "disclosed": k_pay,
                            "disclosure_share": disclosure, "adzuna_estimates_excluded": predicted,
                            "periods_detected": dict(periods)}
    if predicted:
        assumptions.append(f"Excluded {predicted} Adzuna-estimated salaries (not published by the employer).")
    converted = {k: v for k, v in periods.items() if k != "annual"}
    if converted:
        assumptions.append("Converted pay to annual: " + ", ".join(f"{v} {k}" for k, v in converted.items())
                           + f" (hourly x{config.HOURS_PER_YEAR}, daily x{config.DAYS_PER_YEAR}, monthly x12).")
    if target_ccy != local_ccy and k_pay:
        assumptions.append(f"Converted {local_ccy} to {target_ccy} using {config.FX_NOTE}.")
    if k_pay:
        vals = sorted(v for _, v in salary_points)
        p25, med, p75 = quartiles(vals)
        comp.update({"p25": nice_round(p25), "median": nice_round(med), "p75": nice_round(p75),
                     "min": nice_round(vals[0]), "max": nice_round(vals[-1])})
        conf = salary_confidence(k_pay, p25, med, p75)
        card("C1", "compensation", "salary_range",
             f"Published pay has a median of {target_ccy} {comp['median']:,.0f} a year; the middle 50% earn "
             f"{target_ccy} {comp['p25']:,.0f} to {comp['p75']:,.0f} ({k_pay} postings).",
             k_pay, conf, [pid for pid, _ in salary_points], currency=target_ccy, p25=comp["p25"],
             median=comp["median"], p75=comp["p75"], postings_with_pay=k_pay)
        seniority = request.get("seniority", "unspecified")
        if seniority != "unspecified":
            sub = sorted(v for pid, v in salary_points if ex_by_id.get(pid, {}).get("seniority") == seniority)
            if len(sub) >= config.CONF_MIN_N_MEDIUM:
                s25, smed, s75 = quartiles(sub)
                comp["requested_seniority"] = {"level": seniority, "n": len(sub), "p25": nice_round(s25),
                                               "median": nice_round(smed), "p75": nice_round(s75)}
    card("C2", "compensation", "pay_disclosure",
         f"{_pct(disclosure)} of postings ({k_pay} of {n}) publish a salary.",
         n, proportion_confidence(k_pay, n), [pid for pid, _ in salary_points],
         disclosure_share=disclosure, postings_with_pay=k_pay, relevant_postings=n)

    # ---- skills
    counts, display, skill_ids = count_skills({p["id"]: ex_by_id[p["id"]].get("skills", []) for p in extracted})
    n_sk = len(extracted)
    top_skills = [{"skill": display[k], "postings": c, "share": _share(c, n_sk)} for k, c in counts.most_common(15)]
    for i, s in enumerate(top_skills[:6], start=1):
        key = next(k for k in counts if display[k] == s["skill"])
        card(f"S{i}", "skills", "skill_share",
             f"{s['skill']} is asked for in {_pct(s['share'])} of postings ({s['postings']} of {n_sk}).",
             n_sk, proportion_confidence(s["postings"], n_sk), skill_ids[key],
             skill=s["skill"], postings=s["postings"], share=s["share"], of=n_sk)
    if n_sk:
        assumptions.append("Skills are read from the ad text Adzuna returns, which is a shortened snippet; "
                           "skills mentioned only further down an ad are missed, so shares are lower bounds.")

    # ---- market structure: seniority, work mode, reposts
    sen = Counter(ex_by_id[p["id"]].get("seniority", "unspecified") for p in extracted)
    sen_known = {k: v for k, v in sen.items() if k != "unspecified"}
    if sen_known:
        lvl, c = max(sen_known.items(), key=lambda kv: kv[1])
        card("M1", "market", "seniority_mix",
             f"Most postings that state a level are {lvl} roles ({c} of {sum(sen_known.values())}).",
             sum(sen_known.values()), proportion_confidence(c, sum(sen_known.values())),
             [p["id"] for p in extracted if ex_by_id[p["id"]].get("seniority") == lvl],
             level=lvl, postings=c, of=sum(sen_known.values()), mix=dict(sen))
    modes = Counter(ex_by_id[p["id"]].get("work_mode", "unspecified") for p in extracted)
    remote_like = modes.get("remote", 0) + modes.get("hybrid", 0)
    if n_sk and modes.get("unspecified", 0) < n_sk:
        card("M2", "market", "work_mode",
             f"{_pct(_share(remote_like, n_sk))} of postings offer remote or hybrid work ({remote_like} of {n_sk}).",
             n_sk, proportion_confidence(remote_like, n_sk),
             [p["id"] for p in extracted if ex_by_id[p["id"]].get("work_mode") in ("remote", "hybrid")],
             remote_or_hybrid=remote_like, of=n_sk, mix=dict(modes))
    if n:
        card("M3", "market", "reposts",
             f"{_pct(repost_share)} of postings ({len(reposted)}) were posted more than once by the same employer.",
             n, proportion_confidence(len(reposted), n), reposted, reposted=len(reposted), share=repost_share)

    outlook = hiring_outlook(n, share_fresh, len(employers), repost_share, market_total, shortfall)

    titles = Counter(clean_title(p["title"]) for p in pool if clean_title(p["title"]))
    candidate_titles = [{"title": t, "postings": c} for t, c in titles.most_common(8)]

    return {
        "role": request.get("role_title") or "",
        "location": request.get("location") or "",
        "country": config.COUNTRY_NAMES.get(country, country),
        "local_currency": local_ccy,
        "counts": {"relevant": n, "llm_rejected": len(llm_rejected), "extracted": n_sk},
        "demand": {"relevant_postings": n, "market_total": market_total, "share_last_14_days": share_fresh,
                   "median_age_days": median_age, "distinct_employers": len(employers),
                   "top_employers": top_emp, "top5_share": top5_share, "repost_share": repost_share},
        "compensation": comp,
        "skills": {"postings_with_skills": n_sk, "top": top_skills},
        "outlook": outlook,
        "candidate_titles": candidate_titles,
        "cards": cards,
        "pool_ids": [p["id"] for p in pool],
        "assumptions": assumptions,
        "warnings": warnings,
    }
