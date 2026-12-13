from datetime import datetime, timezone

from scout.analytics import (annualise, clean_title, hiring_outlook, merge_postings, proportion_confidence,
                             quartiles, salary_confidence, title_relevance)
from scout.grounding import allowed_numbers, unsupported_numbers
from scout.skills import canonical, count_skills


def test_skill_variants_merge_and_count_once_per_posting():
    counts, display, ids = count_skills({"a": ["Postgres", "PostgreSQL", "SQL"], "b": ["postgresql 15", "power-bi"],
                                         "c": ["PowerBI", "K8s", "AWS S3"]})
    assert counts["PostgreSQL"] == 2          # 'a' counted once despite two spellings
    assert counts["Power BI"] == 2
    assert canonical("K8s") == "Kubernetes"
    assert canonical("Python 3.11") == "Python"
    assert canonical("S3") == "s3"            # version stripping needs a separator


def test_title_relevance():
    v = ["Data Analyst", "Business Intelligence Analyst"]
    assert title_relevance("Senior Data Analyst", v, []) == 1.0
    assert title_relevance("Sr. BI Analyst", v, []) == 1.0
    assert title_relevance("Data Engineer", v, []) < 0.6
    assert title_relevance("Civil Engineer", ["Software Engineer", "Engineer"], ["civil"]) == 0


def test_annualise_periods():
    base = {"salary_is_predicted": False, "title": "", "description": ""}
    assert annualise({**base, "salary_min": 40, "salary_max": 50, "description": "per hour"}, None, "USD")[1] == "hourly"
    assert annualise({**base, "salary_min": 40, "salary_max": 50}, None, "USD")[0] == 45 * 2080
    assert annualise({**base, "salary_min": 50_000, "salary_max": 70_000}, None, "INR")[1] == "monthly"
    assert annualise({**base, "salary_min": 900_000, "salary_max": 1_100_000}, None, "INR") == (1_000_000, "annual")
    assert annualise({**base, "salary_min": 90_000, "salary_max": 110_000, "salary_is_predicted": True}, None, "USD") is None
    assert annualise({**base, "salary_min": 5, "salary_max": 5}, "annual", "USD") is None  # implausible


def test_dedupe_by_id_and_fingerprint():
    postings, fps = {}, {}
    p = {"id": "1", "title": "Data Analyst", "company": "Acme Pvt Ltd", "location": "Pune, MH", "repost_count": 0}
    q = dict(p, id="2", company="ACME Private Limited")
    added, dups = merge_postings(postings, fps, [p, dict(p), q], "x")
    assert (added, dups) == (1, 2)
    assert postings["1"]["repost_count"] == 1


def test_confidence_thresholds():
    assert proportion_confidence(30, 60)[0] == "Medium"   # ±12.4 pts
    assert proportion_confidence(60, 120)[0] == "High"
    assert proportion_confidence(3, 8)[0] == "Low"
    assert salary_confidence(40, 90, 100, 130)[0] == "High"
    assert salary_confidence(40, 50, 100, 200)[0] == "Medium"


def test_quartiles_and_outlook():
    assert quartiles([1.0]) == (1.0, 1.0, 1.0)
    assert quartiles([1, 2, 3, 4, 5])[1] == 3
    o = hiring_outlook(5, 0.9, 5, 0.0, 10, shortfall=True)
    assert o["rating"] == "Hard to fill" and o["low_evidence"]


def test_grounding_guard():
    facts = {"demand": {"relevant_postings": 120, "share_last_14_days": 0.625}, "compensation": {"median": 850000.0}}
    allowed = allowed_numbers(facts)
    assert unsupported_numbers("120 postings, 62% fresh, median 8.5 lakh or 850k", allowed) == []
    assert unsupported_numbers("about 300 postings", allowed) == [300.0]
    assert unsupported_numbers("top 5 employers in 2026", allowed) == []


def test_clean_title():
    assert clean_title("Sr. Data Analyst (Remote) - Gurgaon") == "Data Analyst"


def test_posting_urls_drop_tracking_params_with_app_id():
    from scout.jobs_api import strip_tracking
    assert strip_tracking("https://www.adzuna.in/details/1?utm_medium=api&utm_source=abc123") == "https://www.adzuna.in/details/1"
    assert strip_tracking("https://www.adzuna.com/land/ad/2?se=x&utm_medium=api&utm_source=abc123&v=Y") == "https://www.adzuna.com/land/ad/2?se=x&v=Y"
    assert strip_tracking(None) is None
