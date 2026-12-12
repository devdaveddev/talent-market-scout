from langgraph.store.memory import InMemoryStore

from scout.memory import load_prefs, remember, save_prefs, user_space


def test_observed_fact_never_overrides_explicit():
    store = InMemoryStore()
    assert remember(store, "Ana", "currency", "USD", "explicit")
    assert not remember(store, "ana", "currency", "INR", "observed")   # user ids are case-insensitive
    assert load_prefs(store, "ana")["currency"] == "USD"
    assert remember(store, "ana", "currency", "EUR", "explicit")       # the user can change their mind
    item = store.get(user_space("ana"), "currency").value
    assert (item["value"], item["source"], item["times_seen"]) == ("EUR", "explicit", 1)


def test_repeated_fact_counts_and_upgrades_source():
    store = InMemoryStore()
    remember(store, "u", "last_country", "in", "observed")
    remember(store, "u", "last_country", "in", "explicit")
    item = store.get(user_space("u"), "last_country").value
    assert item["times_seen"] == 2 and item["source"] == "explicit"


def test_save_prefs_keeps_recent_requests_unique_and_bounded():
    store = InMemoryStore()
    for i in range(7):
        save_prefs(store, "u", explicit_currency=None, country_code="in", max_days_old=30, request_text=f"r{i % 6}")
    prefs = save_prefs(store, "u", explicit_currency=None, country_code="gb", max_days_old=60, request_text="r3")
    assert prefs["recent_requests"] == ["r3", "r0", "r5", "r4", "r2"]
    assert prefs["last_country"] == "gb" and prefs["max_days_old"] == 60
    assert "currency" not in prefs
