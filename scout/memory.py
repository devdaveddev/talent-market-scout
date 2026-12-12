"""Cross-run user preferences, stored as one LangGraph Store item per fact.

Layout:  namespace ("scout", "user", <user_id>)  ->  key "currency" / "last_country" / ...
         value {"value": ..., "source": "explicit" | "observed", "updated": iso-time, "times_seen": n}

Every fact carries its provenance. "explicit" means the user said it ("report pay in USD");
"observed" means the agent inferred it from a run (the country last searched). The rule in
`remember` is that an observed value never replaces an explicit one, so a stated preference
survives later runs that merely happen to look different. Per-fact items also make the memory
easy to inspect, list and forget one fact at a time.
"""

from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
from typing import Any, Literal

from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore

from . import config

Source = Literal["explicit", "observed"]
_ROOT = ("scout", "user")
_RECENT_LIMIT = 5
_process_resources = ExitStack()  # keeps the SQLite connection open for the life of the process


def user_space(user_id: str) -> tuple[str, ...]:
    return (*_ROOT, (user_id or "default").strip().lower())


def remember(store: BaseStore, user_id: str, key: str, value: Any, source: Source) -> bool:
    """Write one fact unless it would downgrade an explicit fact to an observed one.

    Returns True if the stored value changed.
    """
    space = user_space(user_id)
    current = store.get(space, key)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if current is not None:
        held = current.value
        if held.get("source") == "explicit" and source == "observed" and held.get("value") != value:
            return False
        if held.get("value") == value:
            store.put(space, key, {**held, "updated": now, "times_seen": held.get("times_seen", 1) + 1,
                                   "source": "explicit" if "explicit" in (held.get("source"), source) else source})
            return False
    store.put(space, key, {"value": value, "source": source, "updated": now, "times_seen": 1})
    return True


def load_prefs(store: BaseStore | None, user_id: str) -> dict[str, Any]:
    """Flat {key: value} view of a user's facts, as the intake prompt and nodes consume them."""
    if store is None:
        return {}
    return {item.key: item.value.get("value") for item in store.search(user_space(user_id), limit=100)}


def save_prefs(store: BaseStore | None, user_id: str, *, explicit_currency: str | None,
               country_code: str | None, max_days_old: int | None, request_text: str) -> dict[str, Any]:
    """Record what this run taught us about the user, then return the updated view."""
    if store is None:
        return {}
    if explicit_currency:
        remember(store, user_id, "currency", explicit_currency, "explicit")
    if country_code:
        remember(store, user_id, "last_country", country_code, "observed")
    if max_days_old and max_days_old != 30:
        remember(store, user_id, "max_days_old", max_days_old, "observed")
    previous = load_prefs(store, user_id).get("recent_requests") or []
    recent = [request_text] + [r for r in previous if r != request_text]
    remember(store, user_id, "recent_requests", recent[:_RECENT_LIMIT], "observed")
    return load_prefs(store, user_id)


def open_store(path=config.MEMORY_DB) -> SqliteStore:
    """File-backed Store, so preferences outlive a CLI process or a server restart."""
    store = _process_resources.enter_context(SqliteStore.from_conn_string(str(path)))
    store.setup()
    return store
