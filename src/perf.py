"""Performance & cost benchmarking.

Produces the latency + cost numbers that make the business case for an
open-source model vs. a proprietary GPT-class incumbent.

What it does:

1. Runs each question N times against the *agent* (Fireworks OSS model)
   and against the *baseline* (the naive ``"Convert this question
   to SQL: {question}"`` prompt, same Fireworks model — isolates the
   architectural improvement).
2. Optionally runs the baseline against an OpenAI proprietary model
   (``--openai-model``) for a head-to-head comparison.
3. Reports latency P50/P95/mean and projects per-query $ + monthly $
   at a target usage scale (1,000 users × 30 queries/day).

Run::

    python -m src.perf
    python -m src.perf --repeats 5 --openai-model gpt-4.1-mini
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI

from .agent import (
    DEFAULT_MODEL,
    FIREWORKS_BASE_URL,
    TextToSQLAgent,
    extract_sql,
)
from .utils import load_db

load_dotenv()


# ---------------------------------------------------------------------------
# Pricing (USD per 1M tokens). Override on the CLI if you have fresher numbers.
# Sources commented inline — always re-verify before quoting in the email.
# ---------------------------------------------------------------------------

# Fireworks serverless pricing for Qwen2.5-Coder-32B (model tier: "Standard
# models 16.1B - 80B" -> $0.90 per 1M tokens, blended in/out).
# https://fireworks.ai/pricing (verify before quoting).
FIREWORKS_DEFAULTS = {
    "input_per_m": 0.90,
    "output_per_m": 0.90,
    "source": "fireworks.ai/pricing (Standard 16.1B-80B, blended)",
}

# GPT-5.4 is a fictional proprietary incumbent used for comparison. We use
# published GPT-4-class pricing as a defensible stand-in and label it clearly.
GPT54_DEFAULTS = {
    "input_per_m": 2.50,   # GPT-4o-class input
    "output_per_m": 10.00, # GPT-4o-class output
    "source": "stand-in: GPT-4o public pricing (substitute the real incumbent numbers)",
}

# Target usage scale for the cost projection.
USERS = 1_000
QUERIES_PER_USER_PER_DAY = 30
QUERIES_PER_DAY = USERS * QUERIES_PER_USER_PER_DAY  # 30,000
DAYS_PER_MONTH = 30


# ---------------------------------------------------------------------------
# Run helpers
# ---------------------------------------------------------------------------


@dataclass
class Sample:
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    ok: bool
    error: Optional[str] = None


def run_agent_samples(
    questions: List[Dict[str, Any]],
    repeats: int,
    db_path: str,
    model: str,
    max_retries: int,
) -> List[Sample]:
    conn = load_db(db_path)
    samples: List[Sample] = []
    for q in questions:
        for _ in range(repeats):
            agent = TextToSQLAgent(conn=conn, model=model, max_retries=max_retries)
            r = agent.ask(q["question"])
            samples.append(
                Sample(
                    latency_s=r.latency_s,
                    prompt_tokens=r.prompt_tokens,
                    completion_tokens=r.completion_tokens,
                    ok=r.ok,
                    error=r.error,
                )
            )
    return samples


def run_baseline_samples(
    questions: List[Dict[str, Any]],
    repeats: int,
    db_path: str,
    model: str,
    base_url: str,
    api_key_env: str,
) -> List[Sample]:
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"{api_key_env} is not set.")
    client = OpenAI(api_key=api_key, base_url=base_url)
    conn = load_db(db_path)
    samples: List[Sample] = []
    for q in questions:
        prompt = f"Convert this question to SQL:\n{q['question']}"
        for _ in range(repeats):
            t0 = time.perf_counter()
            try:
                from .agent import _call_with_backoff
                resp = _call_with_backoff(
                    lambda: client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.0,
                    )
                )
                latency = time.perf_counter() - t0
                sql = extract_sql(resp.choices[0].message.content or "")
                # Try to execute so "ok" is comparable to the agent.
                ok = bool(sql)
                err: Optional[str] = None
                try:
                    import sqlite3

                    conn.execute(sql)
                except sqlite3.Error as e:
                    ok = False
                    err = str(e)
                usage = getattr(resp, "usage", None)
                ptok = getattr(usage, "prompt_tokens", 0) or 0
                ctok = getattr(usage, "completion_tokens", 0) or 0
                samples.append(
                    Sample(
                        latency_s=latency,
                        prompt_tokens=ptok,
                        completion_tokens=ctok,
                        ok=ok,
                        error=err,
                    )
                )
            except Exception as e:  # noqa: BLE001
                samples.append(
                    Sample(latency_s=0.0, prompt_tokens=0, completion_tokens=0, ok=False, error=str(e))
                )
    return samples


# ---------------------------------------------------------------------------
# Stats + cost projection
# ---------------------------------------------------------------------------


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round(p * (len(s) - 1)))))
    return s[k]


def summarize(samples: List[Sample], label: str, pricing: Dict[str, float]) -> Dict[str, Any]:
    lats = [s.latency_s for s in samples if s.latency_s > 0]
    ptoks = [s.prompt_tokens for s in samples]
    ctoks = [s.completion_tokens for s in samples]
    n = len(samples)
    ok = sum(1 for s in samples if s.ok)

    avg_p = statistics.mean(ptoks) if ptoks else 0
    avg_c = statistics.mean(ctoks) if ctoks else 0

    cost_per_query = (
        avg_p / 1_000_000 * pricing["input_per_m"]
        + avg_c / 1_000_000 * pricing["output_per_m"]
    )
    monthly_cost = cost_per_query * QUERIES_PER_DAY * DAYS_PER_MONTH

    return {
        "label": label,
        "n_samples": n,
        "execution_ok_rate": ok / n if n else 0.0,
        "latency_p50_s": _percentile(lats, 0.50),
        "latency_p95_s": _percentile(lats, 0.95),
        "latency_mean_s": statistics.mean(lats) if lats else 0.0,
        "avg_prompt_tokens": avg_p,
        "avg_completion_tokens": avg_c,
        "pricing": pricing,
        "cost_per_query_usd": cost_per_query,
        "monthly_cost_usd_at_customer_scale": monthly_cost,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def print_block(s: Dict[str, Any]) -> None:
    print("\n" + "=" * 80)
    print(f"{s['label']}    (n={s['n_samples']} samples)")
    print("=" * 80)
    print(f"  execution ok rate    : {s['execution_ok_rate']:.1%}")
    print(
        f"  latency p50/p95/mean : {s['latency_p50_s']:.2f}s / "
        f"{s['latency_p95_s']:.2f}s / {s['latency_mean_s']:.2f}s"
    )
    print(
        f"  avg tokens in/out    : {s['avg_prompt_tokens']:.0f} / "
        f"{s['avg_completion_tokens']:.0f}"
    )
    pr = s["pricing"]
    print(
        f"  pricing (USD/1M)     : in={pr['input_per_m']} out={pr['output_per_m']}  "
        f"({pr['source']})"
    )
    print(f"  cost per query (USD) : ${s['cost_per_query_usd']:.6f}")
    print(
        f"  projected monthly $  : ${s['monthly_cost_usd_at_customer_scale']:.2f}  "
        f"(at {QUERIES_PER_DAY:,} queries/day × {DAYS_PER_MONTH} days)"
    )


def print_comparison(blocks: List[Dict[str, Any]]) -> None:
    if len(blocks) < 2:
        return
    base = blocks[-1]  # treat last as the "incumbent" (e.g., GPT-5.4 baseline)
    print("\n" + "#" * 80)
    print(f"COMPARISON  (vs. {base['label']})")
    print("#" * 80)
    for b in blocks[:-1]:
        lat_x = (base["latency_p50_s"] / b["latency_p50_s"]) if b["latency_p50_s"] else float("inf")
        cost_x = (base["cost_per_query_usd"] / b["cost_per_query_usd"]) if b["cost_per_query_usd"] else float("inf")
        save_pct = (
            (base["monthly_cost_usd_at_customer_scale"] - b["monthly_cost_usd_at_customer_scale"])
            / base["monthly_cost_usd_at_customer_scale"]
            * 100
            if base["monthly_cost_usd_at_customer_scale"]
            else 0.0
        )
        print(
            f"  {b['label']:<50} p50 {lat_x:.2f}× faster  | "
            f"cost {cost_x:.2f}× cheaper  | monthly savings {save_pct:.1f}%"
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.perf")
    parser.add_argument("--questions", default="data/dev_questions.json")
    parser.add_argument("--db", default="data/Chinook.db")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Fireworks model for agent + baseline")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument(
        "--openai-model",
        default=None,
        help="Optional OpenAI model id to also run the baseline against (needs OPENAI_API_KEY)",
    )
    parser.add_argument("--input-price", type=float, default=None, help="USD per 1M input tokens (Fireworks)")
    parser.add_argument("--output-price", type=float, default=None, help="USD per 1M output tokens (Fireworks)")
    parser.add_argument("--out", default=None, help="Optional path to dump full metrics JSON")
    args = parser.parse_args(argv)

    if not os.environ.get("FIREWORKS_API_KEY"):
        print("ERROR: FIREWORKS_API_KEY is not set.", file=sys.stderr)
        return 2

    fw_pricing = dict(FIREWORKS_DEFAULTS)
    if args.input_price is not None:
        fw_pricing["input_per_m"] = args.input_price
    if args.output_price is not None:
        fw_pricing["output_per_m"] = args.output_price

    questions = json.loads(Path(args.questions).read_text())
    print(
        f"Loaded {len(questions)} questions; running {args.repeats} repeats each "
        f"(= {len(questions) * args.repeats} samples per condition)."
    )

    blocks: List[Dict[str, Any]] = []

    print("\n[1/3] Agent (Fireworks, schema + retry)...")
    agent_samples = run_agent_samples(
        questions, args.repeats, args.db, args.model, args.max_retries
    )
    agent_summary = summarize(agent_samples, f"AGENT — {args.model}", fw_pricing)
    print_block(agent_summary)
    blocks.append(agent_summary)

    print("\n[2/3] Baseline naive prompt on Fireworks (same model)...")
    bl_fw_samples = run_baseline_samples(
        questions, args.repeats, args.db, args.model, FIREWORKS_BASE_URL, "FIREWORKS_API_KEY"
    )
    bl_fw_summary = summarize(
        bl_fw_samples, f"BASELINE-NAIVE — {args.model} (Fireworks)", fw_pricing
    )
    print_block(bl_fw_summary)
    blocks.append(bl_fw_summary)

    if args.openai_model:
        print(f"\n[3/3] Baseline naive prompt on OpenAI ({args.openai_model})...")
        bl_oai_samples = run_baseline_samples(
            questions,
            args.repeats,
            args.db,
            args.openai_model,
            "https://api.openai.com/v1",
            "OPENAI_API_KEY",
        )
        bl_oai_summary = summarize(
            bl_oai_samples, f"BASELINE-NAIVE — {args.openai_model} (OpenAI)", GPT54_DEFAULTS
        )
        print_block(bl_oai_summary)
        blocks.append(bl_oai_summary)
    else:
        print(
            "\n[3/3] OpenAI head-to-head skipped (pass --openai-model to enable). "
            "Reporting projected cost vs. GPT-5.4 using stand-in pricing only."
        )
        # Synthesize a "what GPT-5.4 would cost at our agent's token usage"
        # row so the email has a real $ comparison even without OPENAI_API_KEY.
        synth = dict(agent_summary)
        synth["label"] = "PROJECTED — agent token usage @ GPT-5.4 stand-in pricing"
        synth["pricing"] = GPT54_DEFAULTS
        synth["cost_per_query_usd"] = (
            agent_summary["avg_prompt_tokens"] / 1_000_000 * GPT54_DEFAULTS["input_per_m"]
            + agent_summary["avg_completion_tokens"] / 1_000_000 * GPT54_DEFAULTS["output_per_m"]
        )
        synth["monthly_cost_usd_at_customer_scale"] = (
            synth["cost_per_query_usd"] * QUERIES_PER_DAY * DAYS_PER_MONTH
        )
        print_block(synth)
        blocks.append(synth)

    print_comparison(blocks)

    if args.out:
        Path(args.out).write_text(json.dumps(blocks, indent=2, default=str))
        print(f"\nWrote metrics to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
