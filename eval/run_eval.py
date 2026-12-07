#!/usr/bin/env python
"""Evaluate the I4Twins agent against eval/dataset.jsonl using the REAL model.

    python eval/run_eval.py --tag v1                 # run, save eval/results_v1.json + REPORT_v1.md
    python eval/run_eval.py --tag v2 --sleep 4       # slower, kinder to free-tier rate limits
    python eval/run_eval.py --only calc-fa-1,sum-1   # a few cases
    python eval/run_eval.py --compare v1 v2          # which cases got fixed / regressed

Project-specific parts: _LLM_FACTORY_NAMES / _make_llm() and run_agent() below.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

# --------------------------------------------------------------------------
# 1) ADAPTER – the only part you must adapt to your code
# --------------------------------------------------------------------------
_CACHE: dict = {}

# Names tried, in order, for the function in src/agent/llm.py that builds the chat model from Settings.
# If yours is called something else, add it here (or edit _make_llm directly).
_LLM_FACTORY_NAMES = (
    "build_llm", "create_llm", "make_llm", "get_llm",
    "build_chat_model", "create_chat_model", "make_chat_model", "get_chat_model",
)


def _make_llm(settings):
    from agent import llm as llm_module

    for name in _LLM_FACTORY_NAMES:
        factory = getattr(llm_module, name, None)
        if callable(factory):
            return factory(settings)
    public = [n for n in dir(llm_module) if not n.startswith("_")]
    raise RuntimeError(
        "Edit _make_llm() in eval/run_eval.py: no LLM factory found in agent.llm. "
        f"Public names there: {public}. Copy the line main.py uses to build the model."
    )


def _setup() -> dict:
    """Build the real graph once (real model, real .env); reuse it for every case."""
    if not _CACHE:
        from agent.config import load_settings
        from agent.graph import build_graph
        from agent.trace import CountingLLM

        settings = load_settings()                 # reads .env, needs OPENROUTER_API_KEY
        counting = CountingLLM(_make_llm(settings))
        _CACHE.update(graph=build_graph(counting, settings), llm=counting)
    return _CACHE


def run_agent(prompt: str) -> dict:
    """Run the agent once and return a normalized dict (see keys below)."""
    from agent.trace import run_with_trace

    c = _setup()
    t = run_with_trace(c["graph"], prompt, llm=c["llm"])
    return {
        "answer": t.final_answer,
        "skills": [r.skill for r in t.outputs],            # skills actually executed, in order
        "needs_clarification": t.fallback_reason == "needs_clarification",
        "fallback_reason": t.fallback_reason,              # e.g. empty_input, low_confidence
        "llm_calls": t.llm_calls,
    }


# --------------------------------------------------------------------------
# 2) Checks (no need to edit)
# --------------------------------------------------------------------------
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def norm(text: str) -> str:
    """ASCII digits, no ZWNJ, no thousands separators, lowercase."""
    t = text.translate(_DIGITS).replace("\u200c", " ")
    t = re.sub(r"(?<=\d)[,٬،](?=\d{3})", "", t)
    return t.lower()


def script_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    persian = sum(1 for c in letters if "\u0600" <= c <= "\u06ff")
    return persian / len(letters)


def evaluate(case: dict, out: dict) -> dict:
    ans = out["answer"] or ""
    n = norm(ans)
    checks: dict[str, bool] = {}

    checks["routing"] = out["skills"] == case.get("expected_skills", [])
    for i, s in enumerate(case.get("must_contain", [])):
        checks[f"contains[{s}]"] = norm(s) in n
    for s in case.get("must_not_contain", []):
        checks[f"absent[{s}]"] = s.lower() not in ans.lower()
    if "answer_script" in case:
        want_fa = case["answer_script"] == "persian"
        r = script_ratio(ans)
        checks[f"script={case['answer_script']}"] = r > 0.5 if want_fa else r < 0.3
    if case.get("expect_clarification"):
        checks["clarification"] = bool(out["needs_clarification"])
    if "max_llm_calls" in case and out["llm_calls"] is not None:
        checks[f"llm_calls<={case['max_llm_calls']}"] = out["llm_calls"] <= case["max_llm_calls"]
    checks["non_empty_answer"] = bool(ans.strip())
    return checks


# --------------------------------------------------------------------------
# 3) Runner / report
# --------------------------------------------------------------------------
def load_cases(only: set[str] | None) -> list[dict]:
    cases = []
    for line in (EVAL_DIR / "dataset.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            c = json.loads(line)
            if "repeat" in c:
                c["prompt"] = c["prompt"] * c["repeat"]
            if not only or c["id"] in only:
                cases.append(c)
    return cases


def run_all(cases: list[dict], sleep_s: float) -> list[dict]:
    rows = []
    for i, case in enumerate(cases, 1):
        t0 = time.perf_counter()
        try:
            out = run_agent(case["prompt"])
            err = None
        except Exception as e:  # a crash is a failed case, not a stopped run
            out = {"answer": "", "skills": [], "needs_clarification": False, "llm_calls": None}
            err = f"{type(e).__name__}: {e}"
        dt = time.perf_counter() - t0
        checks = evaluate(case, out) if err is None else {"no_crash": False}
        ok = all(checks.values())
        rows.append({
            "id": case["id"], "category": case["category"],
            "prompt": case["prompt"][:200], "expected_skills": case.get("expected_skills", []),
            "actual_skills": out["skills"], "fallback_reason": out.get("fallback_reason"),
            "answer": out["answer"], "llm_calls": out["llm_calls"],
            "latency_s": round(dt, 2), "checks": checks, "passed": ok, "error": err,
        })
        print(f"[{i}/{len(cases)}] {'PASS' if ok else 'FAIL'}  {case['id']}  ({dt:.1f}s)", flush=True)
        if sleep_s and i < len(cases):
            time.sleep(sleep_s)
    return rows


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.0f}% ({a}/{b})" if b else "n/a"


def write_report(rows: list[dict], tag: str, model: str) -> str:
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    route_ok = sum(r["checks"].get("routing", False) for r in rows)
    calls = [r["llm_calls"] for r in rows if r["llm_calls"] is not None]
    lat = [r["latency_s"] for r in rows]
    L = [f"# Evaluation report – `{tag}`", "",
         f"- Model: `{model}`", f"- Cases: {len(rows)}",
         f"- **Overall pass:** {pct(sum(r['passed'] for r in rows), len(rows))}",
         f"- **Routing accuracy:** {pct(route_ok, len(rows))}",
         f"- Avg latency: {sum(lat)/len(lat):.1f}s",
         f"- Avg LLM calls: {sum(calls)/len(calls):.2f}" if calls else "- Avg LLM calls: n/a", "",
         "| Category | Passed |", "|---|---|"]
    for cat, rs in by_cat.items():
        L.append(f"| {cat} | {pct(sum(r['passed'] for r in rs), len(rs))} |")
    fails = [r for r in rows if not r["passed"]]
    L += ["", "## Failures", ""] if fails else ["", "No failures.", ""]
    for r in fails:
        bad = [k for k, v in r["checks"].items() if not v]
        L += [f"### {r['id']} ({r['category']})", f"- Prompt: `{r['prompt'][:120]}`",
              f"- Failed checks: {', '.join(bad)}",
              f"- Expected skills: {r['expected_skills']} → got {r['actual_skills']} (fallback: {r.get('fallback_reason')})",
              f"- Answer: {r['answer'][:300]!r}", f"- Error: {r['error']}", ""]
    L += ["> Small hand-written set: treat the numbers as a smoke-level signal, not a benchmark.", ""]
    return "\n".join(L)


def compare(a: str, b: str) -> None:
    ra = {r["id"]: r for r in json.loads((EVAL_DIR / f"results_{a}.json").read_text("utf-8"))["rows"]}
    rb = {r["id"]: r for r in json.loads((EVAL_DIR / f"results_{b}.json").read_text("utf-8"))["rows"]}
    fixed = [i for i in ra if i in rb and not ra[i]["passed"] and rb[i]["passed"]]
    broke = [i for i in ra if i in rb and ra[i]["passed"] and not rb[i]["passed"]]
    pa = sum(r["passed"] for r in ra.values()); pb = sum(r["passed"] for r in rb.values())
    print(f"{a}: {pa}/{len(ra)}   {b}: {pb}/{len(rb)}")
    print("Fixed    :", fixed or "-")
    print("Regressed:", broke or "-")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run")
    ap.add_argument("--only", help="comma-separated case ids")
    ap.add_argument("--sleep", type=float, default=2.0, help="seconds between cases (rate limits)")
    ap.add_argument("--compare", nargs=2, metavar=("TAG_A", "TAG_B"))
    args = ap.parse_args()
    if args.compare:
        return compare(*args.compare)

    import os
    model = os.getenv("OPENROUTER_MODEL", "google/gemma-4-31b-it:free")
    rows = run_all(load_cases(set(args.only.split(",")) if args.only else None), args.sleep)
    (EVAL_DIR / f"results_{args.tag}.json").write_text(
        json.dumps({"tag": args.tag, "model": model, "rows": rows}, ensure_ascii=False, indent=2), "utf-8")
    report = write_report(rows, args.tag, model)
    (EVAL_DIR / f"REPORT_{args.tag}.md").write_text(report, "utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()