"""Step 5.4: Compare evaluation runs recorded in reports/eval_runs.jsonl.

Prints (and saves as Markdown) a per-metric comparison between a baseline run and a candidate
run: mean score, pass rate, and every case whose result changed. This is the regression report:
"did this change to the model / prompt / chunking / embeddings make answers better or worse?"

Run:
  uv run python -m rag_philosophy.report --list                  # show recorded runs
  uv run python -m rag_philosophy.report                         # first run vs latest run
  uv run python -m rag_philosophy.report BASELINE_ID CANDIDATE_ID
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

RUNS_PATH = Path("reports/eval_runs.jsonl")
REGRESSION_TOLERANCE = 0.05  # score drops smaller than this are treated as noise


def load_runs() -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = defaultdict(list)
    for line in RUNS_PATH.open():
        row = json.loads(line)
        runs[row["run_id"]].append(row)
    return dict(sorted(runs.items()))


def describe(run_id: str, rows: list[dict]) -> str:
    cases = len({r["case_id"] for r in rows})
    first = rows[0]
    # Runs recorded before these fields existed used the defaults.
    collection = first.get("collection", "russell_hwp")
    top_k = first.get("top_k", 6)
    return (f"{run_id}  {cases:>2} cases  llm={first['llm']}  index={collection}  top_k={top_k}  "
            f"embed={first['embed_model']}  judge={first['judge']}")


def by_metric(rows: list[dict]) -> dict[str, dict[str, dict]]:
    """metric -> case_id -> row"""
    table: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        table[r["metric"]][r["case_id"]] = r
    return table


def compare(base_id: str, base: list[dict], cand_id: str, cand: list[dict]) -> str:
    b, c = by_metric(base), by_metric(cand)
    lines = [
        f"# Evaluation comparison\n",
        f"- **Baseline:** {describe(base_id, base)}",
        f"- **Candidate:** {describe(cand_id, cand)}\n",
        "Only cases present in both runs are compared.\n",
        "| Metric | Cases | Baseline mean | Candidate mean | Change | Baseline pass | Candidate pass |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    changes: list[str] = []
    errors: list[str] = []
    for metric in sorted(set(b) | set(c)):
        both = sorted(set(b.get(metric, {})) & set(c.get(metric, {})))
        # A metric that errored (judge timeout, bad verdict) has no score: list it, don't average it.
        for k in both:
            for label, run in (("baseline", b), ("candidate", c)):
                if run[metric][k]["score"] is None:
                    errors.append(f"| {k} | {metric} | {label} | {run[metric][k]['reason'][:160]} |")
        shared = [k for k in both if b[metric][k]["score"] is not None and c[metric][k]["score"] is not None]
        if not shared:
            continue
        bs = [b[metric][k]["score"] for k in shared]
        cs = [c[metric][k]["score"] for k in shared]
        bp = sum(b[metric][k]["passed"] for k in shared)
        cp = sum(c[metric][k]["passed"] for k in shared)
        delta = mean(cs) - mean(bs)
        arrow = "▲" if delta > REGRESSION_TOLERANCE else "▼" if delta < -REGRESSION_TOLERANCE else "="
        lines.append(
            f"| {metric} | {len(shared)} | {mean(bs):.2f} | {mean(cs):.2f} | {arrow} {delta:+.2f} "
            f"| {bp}/{len(shared)} | {cp}/{len(shared)} |"
        )
        for k in shared:
            old, new = b[metric][k], c[metric][k]
            if old["passed"] != new["passed"] or abs(new["score"] - old["score"]) > REGRESSION_TOLERANCE:
                verdict = "REGRESSED" if new["score"] < old["score"] else "IMPROVED"
                changes.append(f"| {k} | {metric} | {old['score']:.2f} → {new['score']:.2f} | {verdict} | {new['reason'][:160]} |")

    if errors:
        lines += ["\n## Metrics that errored (not scored)\n", "| Case | Metric | Run | Error |",
                  "| --- | --- | --- | --- |", *errors]

    lines.append("\n## Cases that changed\n")
    if changes:
        lines += ["| Case | Metric | Score | Verdict | Judge's reason (candidate) |", "| --- | --- | --- | --- | --- |", *changes]
    else:
        lines.append(f"None: every shared case is within ±{REGRESSION_TOLERANCE} of the baseline.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline", nargs="?")
    parser.add_argument("candidate", nargs="?")
    parser.add_argument("--list", action="store_true", help="list recorded runs")
    args = parser.parse_args()

    runs = load_runs()
    if args.list or len(runs) < 2 and not args.baseline:
        print("Recorded runs (oldest first):")
        for run_id, rows in runs.items():
            print("  " + describe(run_id, rows))
        if len(runs) < 2:
            print("\nNeed at least two runs to compare.")
        return

    ids = list(runs)
    base_id = args.baseline or ids[0]
    cand_id = args.candidate or ids[-1]
    report = compare(base_id, runs[base_id], cand_id, runs[cand_id])
    print(report)
    out = RUNS_PATH.parent / f"compare_{base_id}_vs_{cand_id}.md"
    out.write_text(report + "\n")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
