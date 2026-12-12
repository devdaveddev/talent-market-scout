"""MarketBrief JSON -> readable Markdown (deterministic, no LLM)."""

from __future__ import annotations

from typing import Any

OUTLOOK_ICON = {"Favourable": "🟢", "Competitive": "🟠", "Hard to fill": "🔴"}


def _money(v: float, ccy: str) -> str:
    return f"{ccy} {v:,.0f}"


def render_markdown(b: dict[str, Any]) -> str:
    notes = b["run_notes"]
    o = b["hiring_outlook"]
    rec = b["recommendations"]
    detail = b.get("market_detail", {})
    out: list[str] = []
    w = out.append

    w(f"# Talent market brief: {b['role']} · {b['location']}")
    w(f"_Generated {notes['generated_at']} · {notes['postings_analysed']} postings analysed · "
      f"source: {notes['data_source']}_\n")
    w(f"**Hiring outlook: {OUTLOOK_ICON.get(o['rating'], '')} {o['rating']}**: {o['reason']}"
      + (" _(low evidence)_" if o["low_evidence"] else "") + "\n")
    w("## Summary\n")
    w(b["summary"] + "\n")

    w("## Insights\n")
    w("| # | Insight | Confidence | Postings |")
    w("|---|---|---|---|")
    for i in b["insights"]:
        w(f"| {i['id']} | {i['statement']} | **{i['confidence']}** ({i['confidence_reason']}) | {i['supporting_postings']} |")
    w("")

    w("## Recommendations\n")
    w(f"- **Job title:** {rec['job_title']}"
      + (f" (alternatives: {', '.join(rec['alternative_titles'])})" if rec["alternative_titles"] else ""))
    band = rec.get("salary_band")
    if band:
        w(f"- **Salary band:** {_money(band['low'], band['currency'])} to {_money(band['high'], band['currency'])} "
          f"a year (median {_money(band['median'], band['currency'])}; {band['based_on_postings']} postings; "
          f"{band['confidence']} confidence). {rec['salary_note']}")
    else:
        w(f"- **Salary band:** not available. {rec['salary_note']}")
    w(f"- **Lead the job description with:** {', '.join(rec['lead_skills']) or '(no skills data)'}\n")

    skills = detail.get("skills", {}).get("top", [])
    if skills:
        w("## Most requested skills\n")
        w(f"_Counted once per posting, across {detail['skills']['postings_with_skills']} postings with readable text._\n")
        w("| Skill | Postings | Share |")
        w("|---|---|---|")
        for s in skills[:12]:
            w(f"| {s['skill']} | {s['postings']} | {s['share'] * 100:.0f}% |")
        w("")
    d = detail.get("demand", {})
    if d.get("top_employers"):
        w("## Top hiring employers\n")
        w("| Employer | Postings |")
        w("|---|---|")
        for e in d["top_employers"]:
            w(f"| {e['employer']} | {e['postings']} |")
        w("")
    comp = detail.get("compensation", {})
    if comp:
        w("## Compensation detail\n")
        w(f"- Postings publishing pay: {comp.get('disclosed', 0)} ({comp.get('disclosure_share', 0) * 100:.0f}%)")
        if comp.get("median"):
            w(f"- Annual pay, {comp['currency']}: 25th pct {comp['p25']:,.0f} · median {comp['median']:,.0f} · "
              f"75th pct {comp['p75']:,.0f} · range {comp['min']:,.0f} to {comp['max']:,.0f}")
        if comp.get("adzuna_estimates_excluded"):
            w(f"- Adzuna salary estimates excluded: {comp['adzuna_estimates_excluded']}")
        if comp.get("periods_detected"):
            w("- Pay periods detected: " + ", ".join(f"{k} {v}" for k, v in comp["periods_detected"].items()))
        w("")

    w("## Hiring outlook signals\n")
    w(f"Market tension score **{o['tension_score']:.2f}** (Favourable < 0.35 ≤ Competitive < 0.55 ≤ Hard to fill)\n")
    w("| Signal | Value (0-1) |")
    w("|---|---|")
    for k, v in o["signals"].items():
        w(f"| {k} | {v:.2f} |")
    w("")

    w("## Run notes\n")
    w(f"- **Request:** {notes['request']}")
    w(f"- **Interpreted as:** " + ", ".join(f"{k}={v}" for k, v in notes["interpreted_as"].items()))
    if notes["questions_and_answers"]:
        w("- **Questions asked:**")
        for qa in notes["questions_and_answers"]:
            w(f"  - _{qa['stage']}_: {qa['question']} → **{qa['answer']}**")
    else:
        w("- **Questions asked:** none (request was clear)")
    plan = notes["search_plan"]
    if plan:
        w(f"- **Search plan:** titles {plan.get('title_variants')}, where '{plan.get('where') or 'whole country'}' "
          f"({plan.get('country_code')}), last {plan.get('max_days_old')} days, target {plan.get('target_postings')}")
    for r in notes["search_rounds"]:
        label = "initial search" if r["round"] == 0 else f"retry {r['round']} (broadened)"
        change = f"; changes: {'; '.join(r['plan_change'])}" if r["plan_change"] else ""
        w(f"- **Round {r['round']}, {label}:** {len(r['queries'])} queries, {r['postings_returned']} returned, "
          f"{r['new_unique_postings']} new unique, {r['relevant_after_round']} relevant in total{change}")
    w(f"- **Postings:** {notes['postings_fetched']} fetched, {notes['duplicates_removed']} duplicates removed, "
      f"{notes['postings_relevant']} relevant, {notes['postings_analysed']} analysed in {notes['analysis_batches']} batch(es)")
    if notes["shortfall"]:
        w("- **Shortfall:** fewer relevant postings than wanted, even after broadening; treat findings as directional.")
    if notes["assumptions"]:
        w("- **Assumptions:**")
        for a in notes["assumptions"]:
            w(f"  - {a}")
    if notes["warnings"]:
        w("- **Warnings:**")
        for x in notes["warnings"]:
            w(f"  - {x}")
    w(f"- **Model:** {notes['model']}")
    w("")

    if b["evidence"]:
        w("## Evidence index\n")
        w("_Postings cited by the insights above (ids appear in the JSON brief)._\n")
        for e in b["evidence"][:40]:
            link = f"[{e['title']}]({e['url']})" if e.get("url") else e["title"]
            w(f"- `{e['id']}` {link}, {e['company']}, {e['location']} ({(e.get('created') or '')[:10]})")
        if len(b["evidence"]) > 40:
            w(f"- … and {len(b['evidence']) - 40} more in brief.json")
    return "\n".join(out) + "\n"
