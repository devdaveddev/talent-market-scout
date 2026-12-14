# Talent Market Scout Agent

A human-in-the-loop agent built with **LangGraph** and **LangChain**. It turns a hiring request such as
`"Data Analyst, Bangalore"` into a short, evidence-backed **talent market brief**: how many jobs are open, what they
pay, which skills employers want, and how hard the role will be to fill. Every number in the brief is computed from
real postings fetched live from the [Adzuna](https://developer.adzuna.com/) jobs API, and each insight lists the
postings behind it. Every cited posting links to the live job opening, in the web page and in the Markdown brief,
so a reader can open the ad and check the number. Tracking parameters that carry the app id are stripped from
those links.

Example session (abridged; the full real runs are in [`samples/`](samples/)):

```
$ uv run scout "Engineer, Texas"
[  2.1s] intake            Parsed: None · Texas (us) · 2 question(s) to ask
⏸  The agent needs clarification (round 1):
  Which kind of engineer do you mean?   1. Software  2. Civil  3. Mechanical  4. Electrical
  > 1
  Should I cover all of Texas or one metro?   1. All of Texas  2. Austin  3. Dallas  4. Houston
  > Austin
[  9.8s] intake            Parsed: Software Engineer · Austin (us) · request is clear
[ 13.0s] plan              Plan: ['Software Engineer', 'Software Developer', ...] in 'Austin', last 30 days
[ 15.2s] scout             Model requested: Software Engineer p1; Software Developer p1
[ 18.9s] tools             Fetched; 93 unique postings so far (last call +41 new)
...
```

The two sample runs are in [`samples/`](samples/) and the one-page write-up is [`WRITEUP.md`](WRITEUP.md).

---

## How it works

```mermaid
graph TD
    START([start]) --> intake
    intake -. "request unclear" .-> clarify
    clarify["clarify ⏸ interrupt()"] --> intake
    intake -. "clear" .-> plan
    intake -. "no searchable country/role after 2 rounds" .-> write_brief
    plan -. "review on" .-> review_plan["review_plan ⏸ interrupt()"]
    review_plan -. "edit" .-> review_plan
    review_plan -. "approve" .-> scout
    plan -. "review off" .-> scout
    scout -. "tool calls" .-> tools
    tools --> scout
    scout -. "model stops / budget spent" .-> assess
    assess -. "too few, retries left" .-> broaden
    broaden --> scout
    assess -. "enough, or 2 retries used" .-> prepare_analysis
    prepare_analysis -. "Send × N batches" .-> analyse_batch
    analyse_batch --> merge
    prepare_analysis -. "nothing to analyse" .-> merge
    merge --> write_brief --> remember --> END([end])
```

| Node | What it does | LLM? |
|---|---|---|
| `intake` | Parses the request (plus any answers) into role, location, country, seniority, work mode and currency, and lists the remaining ambiguities. Loads saved preferences from the Store. | yes, structured `ParsedRequest` |
| `clarify` | **Pause #1.** `interrupt()` with 1–3 questions. On resume, appends the Q&A to state and goes back to `intake`. | no |
| `plan` | Drafts a `SearchPlan`: title variants, words that mark a different occupation, `where`, date window, target. Code then pins the country and target. | yes, structured `SearchPlan` |
| `review_plan` | **Pause #2 (optional).** Approve, edit fields, or give a plain-text change that the LLM applies. Loops on itself until approved. | only for text edits |
| `scout` | The tool-calling step. The model, with `search_jobs` bound, decides which titles and pages to fetch, reads the yield of each call, and decides when to stop. | yes, `bind_tools` |
| `tools` | Runs the model's tool calls, dedupes postings into state, and tells the model how many *new* postings each call added. Enforces the country and the per-round call budget. | no |
| `assess` | Scores each title against the plan (relevance), logs the round, and flags a shortfall on the last retry. | no |
| `broaden` | Widens the plan by one step: retry 1 = longer date window plus adjacent titles; retry 2 = wider geography. | yes, structured `BroadenedPlan` |
| `prepare_analysis` → `analyse_batch` | Fans out batches of 40 postings **in parallel with `Send`**. Each batch extracts relevance, seniority, work mode, skills and pay period for every posting. | yes (fast model), structured `BatchExtraction` |
| `merge` | Fan-in. **All numbers are computed here, in Python**: counts, recency, employers, salary percentiles, skill shares, confidence tags and the outlook score. | no |
| `write_brief` | The LLM words the summary, the insights and the outlook reason, and picks the title and lead skills from the computed lists. A grounding guard checks every number. Code assembles the `MarketBrief` and renders the Markdown. | yes, structured `BriefNarrative` |
| `remember` | Writes user preferences (currency, last country, date window, recent requests) to the LangGraph Store. | no |

### The two routing decisions (conditional edges)

* **Request clear?** `route_after_intake` sends the run to `clarify` while `pending_questions` is non-empty, at most
  `max_clarify_rounds = 2` times. If answers stay vague, `intake` stops asking, takes each question's stated
  `default_assumption`, and records it in the run notes. When no searchable role or country can be determined, the
  run goes straight to `write_brief`, which explains why no search was run instead of guessing.
* **Enough postings?** `route_coverage` checks the number of relevant postings against `min_relevant = 30`. If
  there are too few, it routes to `broaden` → `scout`, **at most twice**. After that the run continues with what it
  has, sets `shortfall`, and says so in the brief.

### State (`scout/state.py`), field by field

| Field | Purpose |
|---|---|
| `raw_request`, `user_id` | Input. `user_id` names the long-term memory namespace. |
| `preferences` | Saved preferences loaded from the Store at intake. |
| `request` | The parsed request (`ParsedRequest`, without the ambiguities). |
| `pending_questions` | Ambiguities waiting for the user. An empty list means the request is clear. |
| `clarify_rounds` | Number of clarification pauses so far (capped). |
| `qa_log` | Every question and answer from both pauses, used in the run notes. |
| `unsupported` | No searchable country/role could be resolved: skip the search. |
| `plan`, `plan_revisions` | The current `SearchPlan` and the number of edits made at review. |
| `scout_log` | The scout model's messages for the **current** fetch round (reset on broaden). |
| `tool_calls_this_round`, `round_calls`, `round_changes` | Per-round API budget, call log, and what `broaden` changed. |
| `postings`, `fingerprints`, `duplicates_removed` | Deduplicated postings keyed by Adzuna id, plus the title+employer+city fingerprints used to catch reposts. |
| `market_totals` | Adzuna's total match count for the main query (market-wide volume). |
| `search_rounds`, `fetch_round`, `relevant_ids`, `shortfall` | Search history, retry counter, title-relevant postings, and the "still too few" flag. |
| `analysis_batches`, `extractions` | Batch count and per-posting LLM extractions. `extractions` uses an `operator.add` reducer so parallel batches merge. |
| `facts` | Every computed number plus the evidence cards (insight id, value, support, confidence, posting ids). |
| `brief`, `brief_markdown` | The output. |
| `assumptions`, `warnings` | Notes that any node can append to (`operator.add` reducers). They end up in the run notes. |

State holds plain dicts and lists, never live Pydantic objects, so every checkpoint stays inspectable and
serialisable. Settings that do not change during a run (`review_plan`, thresholds, batch size) are passed as
LangGraph **runtime context** (`RunContext`), not as state.

### Human in the loop

`clarify` and `review_plan` call `interrupt(payload)`. The checkpointer (`MemorySaver`) saves the state at that
point, and the caller receives the payload (the questions, or the plan). To continue, the caller invokes the graph
on the **same `thread_id`** with `Command(resume=answers)`. LangGraph re-runs the interrupted node from its
beginning, and this time `interrupt()` returns the answers. Nothing before `interrupt()` has side effects, so the
re-run is safe. The CLI, the web UI and the tests all drive this through `scout/runner.py`.

### Tool calling

`search_jobs` (`scout/tools.py`) is a `@tool` with `response_format="content_and_artifact"`. The **model** sees
only a short summary: how many postings came back, the total matching ads, and the common titles. The full postings
travel as the **artifact**, which the `tools` node stores in state, so raw ads never fill the model's context. After
each call the node appends the yield ("kept 41 new unique postings, total now 93 of 150") so the model can judge
whether another page or title variant is worth a call. The model chooses the queries; code enforces the country and
the call budget. If the scout model fails, the node issues one page-1 search per planned title instead.

### Structured output, and keeping numbers honest

* Every LLM step returns a Pydantic model through `with_structured_output`. `scout/llm.py` turns an empty or
  unparsable answer into an error, **retries once**, then tries an optional **fallback model**. If that also fails,
  each node has a deterministic fallback (a naive request parse, a default plan, a fixed broadening rule,
  template wording), so the run never stops.
* **The LLM never does arithmetic.** It extracts per-posting facts and writes sentences. Percentiles, shares, counts
  and confidence are computed in `scout/analytics.py`, and each insight carries the ids of its evidence postings.
* **Grounding guard** (`scout/grounding.py`): every number in the writer's text must match a computed fact, allowing
  for the forms people write (%, k, lakh, million). On a mismatch the writer gets one retry with the offending
  numbers listed. Any field that still fails is replaced by template wording built from the facts. The recommended
  title and lead skills must come from the computed lists.

### Data handling

* **Dedupe:** by Adzuna id (the same ad found by two queries), then by a fingerprint of title, employer and city
  (the same job re-posted or syndicated). Seniority words stay in the fingerprint, so a senior and a junior opening
  at one employer remain two jobs. A fingerprint match increments `repost_count`, which feeds the outlook.
* **Relevance:** a title must contain at least 60% of the words of one planned title variant (seniority words are
  ignored), and must not contain an exclude term such as "civil". The batch LLM can additionally mark a posting
  irrelevant.
* **Salary:** Adzuna's *predicted* salaries are excluded because the employer did not publish them. The pay period
  comes from the ad text first ("per hour", "LPA", "monthly"), then the LLM's reading of the ad, then magnitude caps
  per currency. Pay is annualised (hourly ×2080, daily ×260, monthly ×12). Implausible values are dropped. If the
  user asked for another currency, pay is converted with bundled approximate FX rates, and that is stated in the
  brief. The band reported is the middle 50% (P25–P75) and the median. When a seniority was requested and at least
  10 postings at that level publish pay, the band uses those postings only.
* **Skills:** counted once per posting. Spelling variants are merged by a squash key (`Power-BI` = `PowerBI`), then
  an alias table (`Postgres` → `PostgreSQL`, `k8s` → `Kubernetes`), and the extraction prompt also asks for
  canonical names.

### Confidence tags (thresholds in `scout/config.py`)

| Insight type | High | Medium | Low |
|---|---|---|---|
| Shares (skills, recency, pay disclosure, work mode) | n ≥ 30 **and** Wilson 95% interval within ±12 pts | n ≥ 10 and within ±20 pts | otherwise |
| Salary band | ≥ 30 postings with published pay **and** IQR/median ≤ 0.6 | ≥ 10 postings | fewer |
| Counts (volume, employers) | ≥ 50 relevant postings | ≥ 15 | fewer |

Why these numbers: a ±12-point interval is narrow enough that a skill at 50% and one at 25% cannot swap order, so a
client can safely rely on the ranking. At ±20 points the direction holds but the exact figure does not, so it needs
a caveat. A salary median from fewer than 10 postings moves a lot when one outlier is added or removed. A spread
wider than 60% of the median usually means several levels or job types are mixed together.

### Hiring outlook

Adzuna shows **demand** (ads) but not **supply** (candidates), so the outlook is a demand-side "market tension"
proxy between 0 and 1:

`0.35·freshness (share of ads under 14 days old) + 0.25·breadth (distinct employers / postings) + 0.20·repost pressure + 0.20·volume (log of total matching ads)`

The bands are < 0.35 **Favourable**, < 0.55 **Competitive**, otherwise **Hard to fill**. When a market is still
very thin after both broadened searches, the role is treated as a specialist one (Hard to fill) and flagged as low
evidence. The LLM explains the rating but cannot change it. The weights are judgement calls; see Known limitations.

### Long-term memory (stretch goal)

A file-backed LangGraph `SqliteStore` (`data/memory.sqlite`). Each preference is its own Store item under
`("scout", "user", <user_id>)`, and records where it came from: **explicit** (the user said it, e.g. "in USD") or
**observed** (inferred from a run, e.g. the country last searched), plus when it was last updated and how often it
was seen. An observed value never replaces an explicit one, so a stated preference survives later runs that merely
look different. If you once ask for a brief "in USD", later runs for the same user report pay in USD and say so in
the run notes. The Store also remembers your last country (used when a location is ambiguous), a non-default date
window, and recent requests.

---

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/devdaveddev/talent-market-scout.git && cd talent-market-scout
uv sync
cp .env.example .env      # then fill in the keys
```

* **Adzuna:** free key at <https://developer.adzuna.com/signup>. Set `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`.
* **Fallback source (optional):** [JSearch](https://rapidapi.com/letscrape-6bRBa3QguO5/api/jsearch) serves Google
  for Jobs listings and has a free tier on RapidAPI. Set `JSEARCH_API_KEY`, and when Adzuna is out of quota, down
  or rejects the key, the same search goes to JSearch. Postings are mapped to the same fields, the brief names the
  source, and a warning says the fallback was used. JSearch gives no market-wide ad count, so the volume signal is
  weaker on those runs. With only `JSEARCH_API_KEY` set, JSearch is the only source.
* **LLM:** OpenAI by default (`OPENAI_API_KEY`): `gpt-5.5` for judgement and writing, `gpt-5.4-mini` for the
  high-volume batch extraction, both through OpenAI's strict JSON-schema structured output. `LLM_MODEL` and
  `LLM_FAST_MODEL` override the models; `LLM_PROVIDER=google` (with `GOOGLE_API_KEY`) switches
  provider.

## Run it

**Web UI** (handles both pauses, shows the live trace):

```bash
uv run uvicorn web.app:app --reload
# open http://127.0.0.1:8000
```

**Deploy on Render** (free tier): push the repo to GitHub, then in Render choose *New → Blueprint* and pick the
repo. [`render.yaml`](render.yaml) defines the service (build with `uv`, start `uvicorn`, health check
`/healthz`). Enter `OPENAI_API_KEY`, `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` when prompted.

* **Keep-alive:** free Render services sleep after ~15 idle minutes. The app pings its own public URL
  (`RENDER_EXTERNAL_URL`, which Render sets) at `/healthz` every `KEEP_ALIVE_INTERVAL` seconds (default 600), so it
  stays awake. Locally the loop is off unless `KEEP_ALIVE_URL` is set.
* **Access code:** set `ACCESS_CODE` in Render (the blueprint asks for it). Each run spends OpenAI and Adzuna
  credit, so the run endpoints then need the code; the page shows a field for it and remembers it in the browser.
  The page, `/healthz` and `/api/graph` stay open. Leave it unset locally.
* **External keep-alive:** a sleeping app cannot wake itself, so
  [`.github/workflows/keep-alive.yml`](.github/workflows/keep-alive.yml) also pings `/healthz` from GitHub Actions
  every 10 minutes. Set the repo variable `KEEP_ALIVE_URL` to the Render URL to turn it on; without it the job skips.
* **Ticker:** the page header pings `/healthz` every 30 s and shows *Live · uptime · last check · keep-alive on*,
  amber while the server is waking, red after 3 failed checks.
* Render's disk is ephemeral: saved preferences (`data/memory.sqlite`) and the response cache reset on each deploy,
  and a paused run is lost if the instance restarts.

**CLI:**

```bash
uv run scout "Data Analyst, Bangalore" --out samples/clear_data_analyst_bangalore
uv run scout "Engineer, Texas" --out samples/ambiguous_engineer_texas      # answers questions interactively
uv run scout "Engineer, Texas" --answer Software --answer Austin            # scripted answers
uv run scout "Data Analyst, Pune" --review-plan                             # second pause: approve/edit the plan
uv run scout "Data Analyst, Pune in USD" --user devansh                     # stores currency preference
```

Options: `--min-relevant`, `--target`, `--user`, `-v` (logs).

**Tests** (offline: a fake LLM and a fake jobs API drive every branch, including pause/resume, vague answers, two
broadens, API errors, more than 200 postings, a failed batch, a hallucinated number, plan edits, memory and the
web API):

```bash
uv run pytest -q
```

## Samples

| Folder | Request | Shows |
|---|---|---|
| [`samples/clear_data_analyst_bangalore`](samples/clear_data_analyst_bangalore) | `Data Analyst, Bangalore` | Goes straight through, no questions |
| [`samples/ambiguous_engineer_texas`](samples/ambiguous_engineer_texas) | `Engineer, Texas` | Clarifying pause, then resume |

Each folder has `brief.json`, `brief.md` and `transcript.md` (the questions asked, the answers given, and the node
trace).

## Edge cases

| Case | Behaviour |
|---|---|
| More than 200 postings | Batches of 40 run in parallel with `Send`, then merge. At most 400 postings (newest first) are analysed, to bound cost, and the brief says so. |
| Niche role or small location | Two broadened retries (time window and titles, then geography), then continue with a `shortfall` flag, Low confidence tags and a low-evidence outlook. |
| Vague request or answer | Up to 2 question rounds, then the stated defaults are used and listed as assumptions. If no role or country can be resolved, the brief explains why instead of guessing. |
| Missing or inconsistent salary | Adzuna estimates excluded. Hourly, daily and monthly pay annualised. Implausible values dropped. Disclosure share reported. No band when no posting publishes pay. |
| API rate limits, timeouts, errors | Backoff retries (honouring `Retry-After`), a minimum interval between calls, and a 6-hour response cache. If Adzuna still fails (quota, auth, timeout, server) and `JSEARCH_API_KEY` is set, the search falls back to JSearch (Google for Jobs). Otherwise errors reach the model as tool output; the run continues and the brief lists warnings. |
| Malformed LLM output | Retry, then the fallback model, then a deterministic fallback per node. A failed analysis batch is logged, and pay and volume still use those postings. |

## Known limitations

* **Skills come from snippets.** Adzuna's API returns only the first ~500 characters of each ad, so skills
  mentioned further down are missed. Skill shares are lower bounds, and the brief says so.
* **The outlook is demand-only.** Without candidate supply data, the tension weights and bands are reasoned
  judgement calls, not calibrated against time-to-fill.
* **One main source.** Coverage depends on what Adzuna aggregates; JSearch is only a fallback, not merged in. A thin
  result can be a coverage gap rather than a thin market. The FX rates are static approximations.
* **Relevance is title-based.** Ads with unusual titles are missed, and a generic title can let in ads for a
  neighbouring occupation. The batch LLM catches some of these.
* **In-memory checkpointer.** A paused run is lost if the server restarts. `SqliteSaver` would fix that.

## Project layout

```
scout/
  graph.py        StateGraph wiring (nodes, conditional edges, Send)
  state.py        typed state schema
  schemas.py      Pydantic models: LLM outputs and the MarketBrief
  nodes/          intake+clarify, planning+review+broaden, sourcing (scout/tools/assess), analysis, brief
  tools.py        @tool search_jobs (content + artifact)
  jobs_api.py     Adzuna client, JSearch fallback: retries, throttle, cache, normalisation
  analytics.py    dedupe, relevance, salary, confidence, outlook, facts
  skills.py       skill canonicalisation
  grounding.py    number grounding guard
  llm.py          provider factory, retry + fallback
  memory.py       long-term preferences: one Store item per fact, with provenance
  prompts.py      all prompts
  render.py       Markdown rendering
  runner.py       start / stream / resume (shared by CLI and web)
  cli.py          command line
web/              FastAPI app + single-page UI
tests/            offline tests with fake LLM and fake jobs API
samples/          two real runs
```
