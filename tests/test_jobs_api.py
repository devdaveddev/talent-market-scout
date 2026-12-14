import pytest

from scout import config, jobs_api
from scout.analytics import annualise
from scout.jobs_api import FallbackClient, JobsAPIError, JSearchClient, _date_posted, normalise_jsearch

from .fakes import FakeJobs

JSEARCH_JOB = {
    "job_id": "abc123==", "job_title": "Data Analyst", "employer_name": "Acme",
    "job_city": "Austin", "job_state": "TX", "job_country": "US",
    "job_posted_at_datetime_utc": "2026-12-10T08:00:00.000Z",
    "job_min_salary": 40, "job_max_salary": 50, "job_salary_period": "HOUR",
    "job_description": "<p>SQL and Python</p>", "job_apply_link": "https://jobs.example/apply",
    "job_employment_type": "FULLTIME",
}


def test_normalise_jsearch_maps_fields():
    p = normalise_jsearch(JSEARCH_JOB, "us")
    assert p["id"] == "js-abc123==" and p["source"] == "JSearch"
    assert p["company"] == "Acme" and p["location"] == "Austin, TX"
    assert p["description"] == "SQL and Python" and p["url"] == "https://jobs.example/apply"
    assert p["salary_period"] == "hourly" and not p["salary_is_predicted"]
    value, period = annualise(p, None, "USD")
    assert period == "hourly" and value == 45 * config.HOURS_PER_YEAR


def test_normalise_jsearch_drops_pay_in_another_currency():
    p = normalise_jsearch({**JSEARCH_JOB, "job_salary_currency": "EUR"}, "us")
    assert p["salary_min"] is None and p["salary_max"] is None


def test_date_posted_buckets():
    assert [_date_posted(d) for d in (1, 3, 7, 30, 90)] == ["today", "3days", "week", "month", "all"]


def test_jsearch_search_builds_query(monkeypatch):
    client = JSearchClient("key", cache_ttl_hours=0, min_interval=0)
    seen = {}

    def fake_get(url, params, headers=None):
        seen.update(url=url, params=params, headers=headers)
        return {"status": "OK", "data": {"jobs": [JSEARCH_JOB], "cursor": "x"}}

    monkeypatch.setattr(client, "_get", fake_get)
    res = client.search(country="us", what="data analyst", where="Austin", max_days_old=30)
    assert seen["params"]["query"] == "data analyst in Austin" and seen["params"]["date_posted"] == "month"
    assert seen["headers"]["X-RapidAPI-Key"] == "key" and seen["url"].endswith("/search-v2")
    assert res["source"] == "JSearch" and res["total"] == 0 and len(res["postings"]) == 1


@pytest.mark.parametrize("kind", ["rate_limited", "auth", "server", "timeout", "network"])
def test_fallback_used_when_primary_fails(kind):
    backup = FakeJobs(per_query=3)
    res = FallbackClient(FakeJobs(fail_kind=kind), backup).search(country="us", what="x")
    assert len(res["postings"]) == 3 and kind in res["fallback_reason"] and len(backup.calls) == 1


def test_fallback_not_used_for_bad_queries():
    backup = FakeJobs()
    with pytest.raises(JobsAPIError):
        FallbackClient(FakeJobs(fail_kind="bad_request"), backup).search(country="us", what="x")
    assert backup.calls == []


def test_build_client_picks_what_is_configured(monkeypatch):
    for k, v in {"ADZUNA_APP_ID": "", "ADZUNA_APP_KEY": "", "JSEARCH_API_KEY": "k"}.items():
        monkeypatch.setattr(config, k, v)
    assert isinstance(jobs_api.build_client(), JSearchClient)
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "id")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "key")
    assert isinstance(jobs_api.build_client(), FallbackClient)
    monkeypatch.setattr(config, "JSEARCH_API_KEY", "")
    assert isinstance(jobs_api.build_client(), jobs_api.AdzunaClient)
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "")
    with pytest.raises(JobsAPIError):
        jobs_api.build_client()


def test_run_on_fallback_is_labelled(fake_llm, runner):
    class Tagged(FakeJobs):
        def search(self, **kw):
            res = super().search(**kw)
            for p in res["postings"]:
                p["source"] = "JSearch"
            return {**res, "total": 0, "source": "JSearch"}

    jobs_api.set_client(FallbackClient(FakeJobs(fail_kind="rate_limited"), Tagged()))
    try:
        events = list(runner.start("Data Analyst, Bangalore")[1])
    finally:
        jobs_api.set_client(None)
    notes = events[-1]["brief"]["run_notes"]
    assert notes["data_source"] == "JSearch (Google for Jobs)"
    assert any("JSearch" in w for w in notes["warnings"])
