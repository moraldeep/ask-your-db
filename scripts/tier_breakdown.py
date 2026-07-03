"""Quick per-difficulty-tier breakdown for the synthetic eval.

Usage (from the repo root):
    python scripts/tier_breakdown.py
"""

import json
from collections import defaultdict


def agg(metrics_path: str, label: str, tiers: dict) -> None:
    metrics = json.load(open(metrics_path))
    d = defaultdict(lambda: {"n": 0, "ok": 0, "lat": []})
    for r in metrics["agent"]["per_question"]:
        t = tiers[r["id"]]
        d[t]["n"] += 1
        d[t]["ok"] += int(r["matched_relaxed"])
        d[t]["lat"].append(r["latency_s"])
    print(label)
    print(f"  {'tier':<4} {'n':>3} {'match':>10} {'p50':>8} {'mean':>8}")
    for t in sorted(d):
        v = d[t]
        lat = sorted(v["lat"])
        p50 = lat[len(lat) // 2]
        mean = sum(lat) / v["n"]
        print(
            f"  {t:<4} {v['n']:>3} {v['ok']}/{v['n']} ({100 * v['ok'] / v['n']:>3.0f}%) "
            f"{p50:>6.2f}s {mean:>6.2f}s"
        )


def main() -> None:
    q = json.load(open("data/synthetic_questions.json"))
    tiers = {x["id"]: x["tier"] for x in q}
    agg("data/synthetic_metrics.json", "kimi-k2p6", tiers)
    print()
    agg("data/synthetic_metrics_gptoss.json", "gpt-oss-120b", tiers)


if __name__ == "__main__":
    main()
