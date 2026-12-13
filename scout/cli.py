"""Command-line interface.

    uv run scout "Data Analyst, Bangalore"
    uv run scout "Engineer, Texas" --review-plan --out samples/ambiguous_engineer_texas

At a pause the CLI prints the questions and reads your answers from stdin.
Use --answer (repeatable) to script answers instead, e.g. for recordings.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from .config import RunContext
from .runner import ScoutRunner


class NoInput(Exception):
    pass


def _read(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        raise NoInput from None


def _ask_clarify(payload: dict, scripted: list[str]) -> dict:
    print(f"\n⏸  The agent needs clarification (round {payload['round']}):")
    answers = {}
    for q in payload["questions"]:
        print(f"\n  {q['question']}")
        if q.get("options"):
            for i, o in enumerate(q["options"], 1):
                print(f"    {i}. {o}")
        if scripted:
            ans = scripted.pop(0)
            print(f"  > {ans}   (scripted)")
        else:
            ans = _read("  > ")
        if ans.isdigit() and q.get("options") and 1 <= int(ans) <= len(q["options"]):
            ans = q["options"][int(ans) - 1]
        answers[q["id"]] = ans
    return {"answers": answers}


def _ask_plan(payload: dict, scripted: list[str]) -> str:
    print("\n⏸  Review the search plan:")
    print(json.dumps(payload["plan"], indent=2))
    prompt = "  Press Enter to approve, or type a change (e.g. 'add BI Analyst, last 60 days'): "
    if scripted:
        ans = scripted.pop(0)
        print(prompt + ans + "   (scripted)")
        return ans
    return _read(prompt) or "approve"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="scout", description="Talent Market Scout Agent")
    ap.add_argument("request", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--user", default="default", help="User id for long-term preferences")
    ap.add_argument("--review-plan", action="store_true", help="Pause to approve/edit the search plan")
    ap.add_argument("--answer", action="append", default=[], help="Scripted answer for a pause (repeatable, in order)")
    ap.add_argument("--min-relevant", type=int, default=RunContext.min_relevant)
    ap.add_argument("--target", type=int, default=RunContext.target_postings)
    ap.add_argument("--out", type=Path, help="Folder to save brief.json, brief.md and transcript.md")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # request URLs carry the Adzuna key

    ctx = RunContext(review_plan=args.review_plan, min_relevant=args.min_relevant, target_postings=args.target)
    runner = ScoutRunner()
    scripted = list(args.answer)
    transcript: list[str] = [f"# Run transcript\n\n**Request:** `{args.request}`  \n**User:** `{args.user}`  \n"
                             f"**Settings:** {json.dumps(ctx.__dict__)}\n", "## Trace\n"]
    t0 = time.time()
    try:
        return _run(args, ctx, runner, scripted, transcript, t0)
    except NoInput:
        print("\nThe agent is paused for input but stdin is closed. Re-run in a terminal, "
              "or pass answers with --answer.", file=sys.stderr)
        return 2


def _run(args, ctx, runner, scripted, transcript, t0) -> int:
    thread_id, events = runner.start(args.request, args.user, ctx)
    print(f"▶ thread {thread_id}: {args.request}")
    result = None
    while result is None:
        for ev in events:
            if ev["type"] == "node":
                line = f"[{time.time() - t0:5.1f}s] {ev['node']:<17} {ev['summary']}"
                print(line)
                transcript.append(f"- `{ev['node']}`: {ev['summary']}")
            elif ev["type"] == "interrupt":
                p = ev["payload"]
                if p["type"] == "clarify":
                    transcript.append(f"\n**⏸ Paused: clarifying questions (round {p['round']})**\n")
                    transcript += [f"  - {q['question']} _(options: {', '.join(q.get('options', [])) or 'free text'})_"
                                   for q in p["questions"]]
                    resume = _ask_clarify(p, scripted)
                    transcript += [f"\n**▶ Resumed with answers:** `{json.dumps(resume['answers'])}`\n"]
                else:
                    transcript.append(f"\n**⏸ Paused: plan review**\n\n```json\n{json.dumps(p['plan'], indent=2)}\n```")
                    resume = _ask_plan(p, scripted)
                    transcript.append(f"\n**▶ Resumed with:** `{resume}`\n")
                events = runner.resume(thread_id, resume)
                break
            elif ev["type"] == "done":
                result = ev
        else:
            if result is None:
                print("Run ended without a brief.", file=sys.stderr)
                return 1

    md = result["markdown"] or ""
    print("\n" + md)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "brief.json").write_text(json.dumps(result["brief"], indent=2, ensure_ascii=False))
        (args.out / "brief.md").write_text(md)
        transcript.append(f"\n_Total time: {time.time() - t0:.0f}s_\n")
        (args.out / "transcript.md").write_text("\n".join(transcript) + "\n")
        print(f"Saved to {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
