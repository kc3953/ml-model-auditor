"""Score the auditor against the planted issues in expected.json.

    python evaluation/run_eval.py --static          # free, offline
    python evaluation/run_eval.py --runs 3          # needs OPENAI_API_KEY; makes real API calls
    ... --heldout                                   # the second, held-out set

Writes evaluation/results/<mode>.json and .md. Every number comes from the run itself.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from auditor.agent import DEFAULT_MODEL, run_audit, run_static  # noqa: E402
from auditor.parser import parse_csv, parse_pipeline  # noqa: E402


def matches(finding, want: dict) -> bool:
    """Same category, in an accepted place, and naming the right column where the label requires it."""
    if finding.category != want["category"]:
        return False
    text = " ".join([finding.title, finding.why_it_matters, *[e.snippet for e in finding.evidence]]).lower()
    if want.get("mentions", "").lower() not in text:
        return False
    return "at" not in want or any(re.match(re.escape(a) + r"(?!\d)", e.location) for a in want["at"] for e in finding.evidence)


def score(report, case: dict) -> dict:
    wanted = sorted(case["expected"], key=lambda w: "mentions" not in w)  # most specific label first
    hit, false_pos = set(), []
    for f in report.findings:
        options = [w["issue"] for w in wanted if matches(f, w)]
        if options:
            hit.add(next((o for o in options if o not in hit), options[0]))
        elif not any(matches(f, a) for a in case["acceptable"]):
            false_pos.append(f"[{f.severity}, {f.status}, {f.source}] {f.title}")
    return {"hits": sorted(hit), "missed": [w["issue"] for w in wanted if w["issue"] not in hit], "false_positives": false_pos}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--static", action="store_true", help="static checks only, no API")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--heldout", action="store_true", help="use expected_heldout.json instead of expected.json")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()
    cases = json.loads((ROOT / "evaluation" / ("expected_heldout.json" if args.heldout else "expected.json")).read_text())["cases"]
    rows = []
    for run in range(1, (1 if args.static else args.runs) + 1):
        for case in cases:
            path = ROOT / case["file"]
            pipeline = parse_pipeline(path.name, path.read_bytes())
            df = parse_csv((ROOT / case["csv"]).read_bytes())[0] if case.get("csv") else None
            report = run_static(pipeline, df) if args.static else run_audit(pipeline, df, model=args.model)
            completed = report.mode == ("static-only" if args.static else "agent")
            row = {"run": run, "case": case["name"], "completed": completed, "expected": len(case["expected"]), **score(report, case),
                   "tools": [c.tool for c in report.tool_calls], **report.usage.model_dump()}
            rows.append(row)
            print(f"run {run} {case['name']:<30} hit {len(row['hits'])}/{row['expected']} fp {len(row['false_positives'])} {'ok' if completed else 'FELL BACK'}", flush=True)

    tp, fp = sum(len(r["hits"]) for r in rows), sum(len(r["false_positives"]) for r in rows)
    fn = sum(len(r["missed"]) for r in rows)
    summary = {
        "date": str(date.today()), "benchmark": "held-out" if args.heldout else "main", "mode": "static checks only" if args.static else f"agent ({args.model})", "audits": len(rows),
        "precision": round(tp / (tp + fp), 3) if tp + fp else None, "recall": round(tp / (tp + fn), 3), "true_positives": tp,
        "false_positives": fp, "missed": fn, "completion_rate": round(sum(r["completed"] for r in rows) / len(rows), 3)}
    if not args.static:
        costs = [r["estimated_cost_usd"] for r in rows if r["estimated_cost_usd"] is not None]
        summary |= {"median_latency_s": statistics.median(r["latency_s"] for r in rows), "max_latency_s": max(r["latency_s"] for r in rows),
                    "mean_input_tokens": round(statistics.mean(r["input_tokens"] for r in rows)),
                    "mean_output_tokens": round(statistics.mean(r["output_tokens"] for r in rows)),
                    "mean_cost_usd": round(statistics.mean(costs), 5) if costs else None, "total_cost_usd": round(sum(costs), 4) if costs else None}
    md = [f"# Evaluation: {summary['mode']}", "", "| Measure | Value |", "|---|---|", *[f"| {k} | {v} |" for k, v in summary.items()], "",
          "| Run | Case | Found | False positives | Tools called |", "|---|---|---|---|---|"]
    md += [f"| {r['run']} | {r['case']} | {len(r['hits'])}/{r['expected']} | {len(r['false_positives'])} | {', '.join(r['tools'])} |" for r in rows]
    md += ["", "## Misses and false positives", ""]
    md += [f"- Run {r['run']}, {r['case']}, missed: {m}" for r in rows for m in r["missed"]]
    md += [f"- Run {r['run']}, {r['case']}, false positive: {m}" for r in rows for m in r["false_positives"]]
    out = ROOT / "evaluation" / "results"
    out.mkdir(exist_ok=True)
    name = ("static" if args.static else "agent") + ("_heldout" if args.heldout else "")
    (out / f"{name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")
    (out / f"{name}.md").write_text("\n".join(md) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
