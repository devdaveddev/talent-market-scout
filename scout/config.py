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

    review_plan: bool = False        # second human-in-the-loop pause (approve/edit the plan)
    min_relevant: int = 30           # "enough postings?" threshold
    target_postings: int = 150       # what the scout aims to collect
    max_broaden: int = 2             # spec: broaden at most twice
    max_clarify_rounds: int = 2      # ask at most twice, then assume and say so
    tool_calls_per_round: int = 6    # API budget per fetch round
    batch_size: int = 40             # postings per analysis batch (Send fan-out)
    max_analyse: int = 400           # cap on postings sent to the LLM (cost guard)


# --- Adzuna coverage -------------------------------------------------------

ADZUNA_COUNTRIES: dict[str, str] = {  # country code -> local currency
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

# Approximate static FX rates (1 unit -> USD). Used ONLY when the user asks for a
# currency other than the market's local one; every conversion is logged as an
# assumption in the brief's run notes.
FX_TO_USD: dict[str, float] = {
    "USD": 1.0, "GBP": 1.27, "EUR": 1.08, "INR": 0.0118, "AUD": 0.65, "CAD": 0.72,
    "CHF": 1.13, "BRL": 0.18, "MXN": 0.054, "NZD": 0.59, "PLN": 0.25, "SGD": 0.74,
    "ZAR": 0.055,
}
FX_NOTE = "approximate static FX rates bundled with the agent (not live)"

# Salary period detection. A posting's pay is read as hourly / monthly when the
# text says so; otherwise these magnitude caps (local currency) catch the
# obvious cases. Above the monthly cap a value is treated as annual.
PAY_CAPS: dict[str, tuple[float, float]] = {  # currency -> (hourly_max, monthly_max)
    "USD": (250, 15_000), "GBP": (200, 12_000), "EUR": (200, 12_000), "CAD": (300, 16_000),
    "AUD": (300, 16_000), "NZD": (300, 14_000), "CHF": (250, 15_000), "SGD": (300, 20_000),
    "INR": (3_000, 200_000), "BRL": (500, 40_000), "MXN": (1_500, 120_000),
    "PLN": (500, 40_000), "ZAR": (2_000, 150_000),
}
HOURS_PER_YEAR = 2080
DAYS_PER_YEAR = 260

# Annualised values outside this band (in USD-equivalent) are treated as data errors.
PLAUSIBLE_ANNUAL_USD = (1_500, 1_500_000)


# --- confidence and outlook thresholds -------------------------------------
# See README "Confidence tags" for the reasoning behind each number.

CONF_PROPORTION_HIGH = 0.12      # Wilson 95% half-width (share insights)
CONF_PROPORTION_MEDIUM = 0.20
CONF_MIN_N_HIGH = 30
CONF_MIN_N_MEDIUM = 10
CONF_SALARY_MAX_REL_IQR = 0.60   # (p75 - p25) / median, "consistent" pay evidence

OUTLOOK_WEIGHTS = {"freshness": 0.35, "breadth": 0.25, "repost": 0.20, "volume": 0.20}
OUTLOOK_BANDS = (0.35, 0.55)     # < first = Favourable, < second = Competitive, else Hard to fill
VOLUME_SATURATION = 20_000       # market-wide ad count at which the volume signal maxes out


# --- external services -----------------------------------------------------

ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")
ADZUNA_MIN_INTERVAL = float(os.getenv("ADZUNA_MIN_INTERVAL", "1.0"))   # seconds between calls
ADZUNA_CACHE_TTL_HOURS = float(os.getenv("ADZUNA_CACHE_TTL_HOURS", "6"))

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
