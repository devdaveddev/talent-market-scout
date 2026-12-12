# Talent Market Scout: write-up

## Architecture

The agent is one LangGraph `StateGraph` with 13 nodes. The guiding rule: **the model judges and words; code
counts.** The LLM is used where judgement is needed: reading an ambiguous request, choosing title variants,
deciding which searches to run, reading one posting at a time for skills and seniority, and writing sentences.
Everything a client might quote, such as counts, percentiles, shares, confidence and the outlook band, is computed
in Python from the postings. Each insight carries the ids of the postings behind it. That makes the brief
reproducible, and lets me check the writer: a grounding guard rejects any number in its text that is not in the
computed facts.

The flow is intake → (clarify ⟲) → plan → (review ⟲) → scout ⇄ tools → assess → (broaden ⟲, at most 2) →
parallel batch analysis (`Send`) → merge → write → remember. Decisions are made in conditional edges, not inside
prompts. `route_after_intake` asks whether the request is clear, and `route_coverage` asks whether there are enough
relevant postings. Both are small pure functions over state, so they are easy to test. Sourcing is a real
tool-calling loop: the model, with `search_jobs` bound, chooses titles and pages and sees each call's *marginal
yield* (new unique postings). It stops when more calls stop paying off. Raw postings travel as the tool's
*artifact* into state and never enter the model's context. State is plain JSON-like data with reducers only where
nodes write in parallel (`extractions`) or append notes (`assumptions`, `warnings`). Fixed run settings are passed
as runtime context, not state.

## Human in the loop

Pause #1 (`clarify`) happens only when the intake model flags an ambiguity that would change the results, such as
"Engineer" (software, civil, mechanical?) or "Texas" (the whole state or one metro?). Code also asks when no
supported country can be found. `interrupt()` returns up to 3 questions with options. The CLI or web UI resumes the
same `thread_id` with `Command(resume=answers)`. The node re-runs from the top, `interrupt()` now returns the
answers, and the graph loops back to `intake` to re-read the request with them. Vague answers are allowed one more
round. After that the agent stops asking, uses each question's stated default, and writes that down in the run
notes. Pause #2 (`review_plan`, optional) lets the user approve the search plan, or edit it with fields or plain
text, before any API call is made. A LangGraph `Store` keeps preferences such as currency across runs.

## Failure modes (honest)

* **Skills are undercounted.** Adzuna's API returns ~500-character snippets, so skills listed further down an ad
  are invisible. Shares are lower bounds. The ranking is more trustworthy than the absolute percentages.
* **The outlook is a proxy.** There is no supply data, so "Hard to fill" really means "strong, fresh, widespread
  demand with reposting". The weights are judgement calls and have not been validated against real time-to-fill.
* **Title-based relevance** misses ads with creative titles and can let in neighbouring roles with generic
  titles. The batch LLM's relevance flag catches some of these, but not all.
* **Salary period inference** can misread ambiguous figures (for example, a low annual figure taken as monthly).
  Explicit wording wins, and implausible values are dropped, but edge cases remain. Pay disclosure in some markets
  (for example India) is low, so bands there often rest on few postings, and the confidence tags show it.
* **Single source and static FX rates.** A thin result may reflect Adzuna's coverage rather than the market.
* **LLM variance.** Intake may occasionally ask about something it did not need to, or miss a real ambiguity. The
  2-round cap bounds the cost of the first; the second shows up in the run notes as the interpretation used.

## What's next

1. Fetch full ad text (where the source's terms allow) to fix the skills undercount; add a second jobs source.
2. Calibrate the outlook against real time-to-fill data, or add supply signals such as candidate profiles.
3. `SqliteSaver`/Postgres checkpointer and a deployed instance, so paused runs survive restarts.
4. An eval set of ~30 requests with expected clarifications and hand-checked briefs, run in CI with recorded API
   responses.
5. Per-seniority salary bands and trends over time, using repeated runs stored in the Store.
