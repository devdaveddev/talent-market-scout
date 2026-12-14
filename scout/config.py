"""Static configuration: environment settings, per-run knobs and reference tables.

Everything tunable lives here so the thresholds the agent uses are visible in
one place (and can be defended in the write-up).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("SCOUT_DATA_DIR", ROOT / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class RunContext:
    """Per-run settings passed to the graph as LangGraph *runtime context*.

    They are not part of the state because they never change during a run;
    they are passed again on every invoke/resume.
    """

    review_plan: bool = False
    min_relevant: int = 30
    target_postings: int = 150
    max_broaden: int = 2
    max_clarify_rounds: int = 2
    tool_calls_per_round: int = 6
    batch_size: int = 40
    max_analyse: int = 400


ADZUNA_COUNTRIES: dict[str, str] = {
    "gb": "GBP", "us": "USD", "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL",
    "ca": "CAD", "ch": "CHF", "de": "EUR", "es": "EUR", "fr": "EUR", "in": "INR",
    "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD",
    "za": "ZAR",
}

COUNTRY_NAMES: dict[str, str] = {
    "gb": "United Kingdom", "us": "United States", "at": "Austria", "au": "Australia",
    "be": "Belgium", "br": "Brazil", "ca": "Canada", "ch": "Switzerland", "de": "Germany",
    "es": "Spain", "fr": "France", "in": "India", "it": "Italy", "mx": "Mexico",
    "nl": "Netherlands", "nz": "New Zealand", "pl": "Poland", "sg": "Singapore",
    "za": "South Africa",
}

FX_TO_USD: dict[str, float] = {
    "USD": 1.0, "GBP": 1.27, "EUR": 1.08, "INR": 0.0118, "AUD": 0.65, "CAD": 0.72,
    "CHF": 1.13, "BRL": 0.18, "MXN": 0.054, "NZD": 0.59, "PLN": 0.25, "SGD": 0.74,
    "ZAR": 0.055,
}
FX_NOTE = "approximate static FX rates bundled with the agent (not live)"

PAY_CAPS: dict[str, tuple[float, float]] = {
    "USD": (250, 15_000), "GBP": (200, 12_000), "EUR": (200, 12_000), "CAD": (300, 16_000),
    "AUD": (300, 16_000), "NZD": (300, 14_000), "CHF": (250, 15_000), "SGD": (300, 20_000),
    "INR": (3_000, 200_000), "BRL": (500, 40_000), "MXN": (1_500, 120_000),
    "PLN": (500, 40_000), "ZAR": (2_000, 150_000),
}
HOURS_PER_YEAR = 2080
DAYS_PER_YEAR = 260

PLAUSIBLE_ANNUAL_USD = (1_500, 1_500_000)


CONF_PROPORTION_HIGH = 0.12
CONF_PROPORTION_MEDIUM = 0.20
CONF_MIN_N_HIGH = 30
CONF_MIN_N_MEDIUM = 10
CONF_SALARY_MAX_REL_IQR = 0.60

OUTLOOK_WEIGHTS = {"freshness": 0.35, "breadth": 0.25, "repost": 0.20, "volume": 0.20}
OUTLOOK_BANDS = (0.35, 0.55)
VOLUME_SATURATION = 20_000


ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")
ADZUNA_MIN_INTERVAL = float(os.getenv("ADZUNA_MIN_INTERVAL", "1.0"))
ADZUNA_CACHE_TTL_HOURS = float(os.getenv("ADZUNA_CACHE_TTL_HOURS", "6"))
JSEARCH_API_KEY = os.getenv("JSEARCH_API_KEY", "")
JSEARCH_HOST = os.getenv("JSEARCH_HOST", "jsearch.p.rapidapi.com")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
DEFAULT_MODELS = {
    "openai": ("gpt-5.5", "gpt-5.4-mini"),
    "google": ("gemini-2.5-pro", "gemini-2.5-flash"),
}
LLM_MODEL = os.getenv("LLM_MODEL") or DEFAULT_MODELS.get(LLM_PROVIDER, ("", ""))[0]
LLM_FAST_MODEL = os.getenv("LLM_FAST_MODEL") or DEFAULT_MODELS.get(LLM_PROVIDER, ("", ""))[1]
LLM_FALLBACK_PROVIDER = os.getenv("LLM_FALLBACK_PROVIDER", "").lower()
LLM_FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", "")

MEMORY_DB = Path(os.getenv("SCOUT_MEMORY_DB", DATA_DIR / "memory.sqlite"))
