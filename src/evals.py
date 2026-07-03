"""Evaluation harness for text-to-SQL quality.

Two metrics (README "What does 'correct' mean for text-to-SQL?"):

1. ``execution_accuracy``  — generated SQL runs without a SQLite error.
2. ``result_set_match``    — generated SQL's result set equals the gold
   result set. Order-sensitive iff the gold SQL contains ``ORDER BY``;
   otherwise multiset (sorted) compare. Numeric values are compared
   with a small tolerance.

Run::

    python -m src.evals                              # full pipeline + dev_answers.json
    python -m src.evals --baseline                   # also run the naive single-line prompt
    python -m src.evals --questions data/synthetic_questions.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from .agent import (
    DEFAULT_MODEL,
    FIREWORKS_BASE_URL,
    TextToSQLAgent,
    extract_sql,
)
from .utils import load_db, query_db

load_dotenv()


# ---------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------


def _normalize_cell(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, float):
        if math.isnan(v):
            return None
        return round(v, 2)
    if isinstance(v, int):
        return v
    return str(v).strip()


def _rows_to_tuples(rows: List[Dict[str, Any]]) -> List[tuple]:
    """Order-agnostic-on-columns conversion: sort each row's items by key."""
    out: List[tuple] = []
    for r in rows:
        items = sorted(
            ((k, _normalize_cell(v)) for k, v in r.items()), key=lambda kv: kv[0]
        )
        out.append(tuple(items))
    return out


def _df_to_rows(df: pd.DataFrame) -> List[Dict[str, Any]]:
    return df.to_dict(orient="records") if df is not None else []


def result_set_match_strict(
    generated: pd.DataFrame,
    expected: List[Dict[str, Any]],
    gold_sql: str,
) -> bool:
    """Strict: identical column NAMES and identical values, multiset over rows."""
    if generated is None:
        return False
    gen_rows = _rows_to_tuples(_df_to_rows(generated))
    exp_rows = _rows_to_tuples(expected)
    if len(gen_rows) != len(exp_rows):
        return False
    order_sensitive = re.search(r"\border\s+by\b", gold_sql, re.IGNORECASE) is not None
    if order_sensitive:
        return gen_rows == exp_rows
    return sorted(gen_rows) == sorted(exp_rows)


def _row_satisfies(gold_row: Dict[str, Any], gen_row: Dict[str, Any]) -> bool:
    """A generated row 'satisfies' a gold row if every gold VALUE is present
    in the generated row (ignoring column names, with substring fallback for
    strings — handles e.g. gold 'Jane Peacock' vs gen FirstName='Jane',
    LastName='Peacock')."""
    gen_values = [_normalize_cell(v) for v in gen_row.values()]
    gen_str_blob = " ".join(str(v) for v in gen_values if isinstance(v, str))
    for gv_raw in gold_row.values():
        gv = _normalize_cell(gv_raw)
        if gv is None:
            continue
        if isinstance(gv, (int, float)):
            # numeric: match by value with tolerance
            ok = False
            for v in gen_values:
                if isinstance(v, (int, float)) and abs(float(v) - float(gv)) < 0.02:
                    ok = True
                    break
            if not ok:
                return False
        else:
            sv = str(gv)
            if sv in gen_values or sv in gen_str_blob:
                continue
            return False
    return True


def result_set_match_relaxed(
    generated: pd.DataFrame,
    expected: List[Dict[str, Any]],
    gold_sql: str,
) -> bool:
    """Relaxed (Spider-style): ignore column names; allow generated to have
    EXTRA columns; numeric tolerance ±0.02; string substring match for
    concatenated-name cases. Row count must equal.

    Order-sensitive ONLY when gold has both ORDER BY and LIMIT (top-N
    selection); a bare ORDER BY is treated as display sort and ignored
    for matching."""
    if generated is None:
        return False
    gen_rows = _df_to_rows(generated)
    if len(gen_rows) != len(expected):
        return False
    has_order = re.search(r"\border\s+by\b", gold_sql, re.IGNORECASE) is not None
    has_limit = re.search(r"\blimit\b\s+\d+", gold_sql, re.IGNORECASE) is not None
    order_sensitive = has_order and has_limit
    if order_sensitive:
        return all(_row_satisfies(g, r) for g, r in zip(expected, gen_rows))
    # Greedy bipartite-ish matching for unordered case.
    available = list(range(len(gen_rows)))
    for gold_row in expected:
        match_idx = None
        for i in available:
            if _row_satisfies(gold_row, gen_rows[i]):
                match_idx = i
                break
        if match_idx is None:
            return False
        available.remove(match_idx)
    return True


# Back-compat alias used by run_baseline / evaluate calls below.
result_set_match = result_set_match_relaxed


# ---------------------------------------------------------------------------
# Answer summary (deterministic — Decision 5)
# ---------------------------------------------------------------------------


def summarize_rows(df: pd.DataFrame, max_rows: int = 10) -> str:
    if df is None or df.empty:
        return "(no rows)"
    n = len(df)
    head = df.head(max_rows)
    lines = []
    cols = list(head.columns)
    for _, row in head.iterrows():
        parts = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                v = f"{v:.2f}"
            parts.append(f"{c}={v}")
        lines.append("; ".join(parts))
    summary = " | ".join(lines)
    if n > max_rows:
        summary += f" | (+{n - max_rows} more rows)"
    return summary


# ---------------------------------------------------------------------------
# Baseline (naive single-line prompt)
# ---------------------------------------------------------------------------


BASELINE_PROMPT = "Convert this question to SQL:\n{question}"


def run_baseline(
    client: OpenAI, model: str, conn: sqlite3.Connection, question: str
) -> Dict[str, Any]:
    """Mimic the naive prototype prompt exactly. No schema, no retry."""
    from .agent import _call_with_backoff
    t0 = time.perf_counter()
    resp = _call_with_backoff(
        lambda: client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": BASELINE_PROMPT.format(question=question)}],
            temperature=0.0,
        )
    )
    sql = extract_sql(resp.choices[0].message.content or "")
    latency = time.perf_counter() - t0
    usage = getattr(resp, "usage", None)
    ptok = getattr(usage, "prompt_tokens", 0) or 0
    ctok = getattr(usage, "completion_tokens", 0) or 0
    try:
        rows = query_db(conn, sql, return_as_df=True)
        err = None
    except (sqlite3.Error, pd.errors.DatabaseError) as e:
        rows = None
        err = str(e)
    return {
        "sql": sql,
        "rows": rows,
        "error": err,
        "latency_s": latency,
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
    }


# ---------------------------------------------------------------------------
# Eval driver
# ---------------------------------------------------------------------------


@dataclass
class PerQuestion:
    id: str
    question: str
    sql: str
    answer: str
    executed: bool
    matched_strict: Optional[bool]   # column-name + value exact (multiset)
    matched_relaxed: Optional[bool]  # value-only, Spider-style
    error: Optional[str]
    attempts: int
    latency_s: float
    prompt_tokens: int
    completion_tokens: int


def _score(rows: pd.DataFrame, expected, gold_sql) -> tuple[Optional[bool], Optional[bool]]:
    if expected is None or gold_sql is None:
        return None, None
    if rows is None:
        return False, False
    return (
        result_set_match_strict(rows, expected, gold_sql),
        result_set_match_relaxed(rows, expected, gold_sql),
    )


def evaluate(
    questions: List[Dict[str, Any]],
    db_path: str,
    model: str,
    max_retries: int,
) -> List[PerQuestion]:
    conn = load_db(db_path)
    results: List[PerQuestion] = []
    for q in questions:
        agent = TextToSQLAgent(conn=conn, model=model, max_retries=max_retries)
        r = agent.ask(q["question"])
        ms, mr = _score(r.rows, q.get("expected_result"), q.get("gold_sql"))
        results.append(
            PerQuestion(
                id=q["id"],
                question=q["question"],
                sql=r.sql,
                answer=summarize_rows(r.rows) if r.ok else f"(error: {r.error})",
                executed=r.ok,
                matched_strict=ms,
                matched_relaxed=mr,
                error=r.error,
                attempts=r.attempts,
                latency_s=r.latency_s,
                prompt_tokens=r.prompt_tokens,
                completion_tokens=r.completion_tokens,
            )
        )
    return results


def evaluate_baseline(
    questions: List[Dict[str, Any]],
    db_path: str,
    model: str,
) -> List[PerQuestion]:
    conn = load_db(db_path)
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise RuntimeError("FIREWORKS_API_KEY not set")
    client = OpenAI(api_key=api_key, base_url=FIREWORKS_BASE_URL)
    out: List[PerQuestion] = []
    for q in questions:
        r = run_baseline(client, model, conn, q["question"])
        executed = r["error"] is None and r["rows"] is not None
        ms, mr = _score(r["rows"] if executed else None, q.get("expected_result"), q.get("gold_sql"))
        out.append(
            PerQuestion(
                id=q["id"],
                question=q["question"],
                sql=r["sql"],
                answer=summarize_rows(r["rows"]) if executed else f"(error: {r['error']})",
                executed=executed,
                matched_strict=ms,
                matched_relaxed=mr,
                error=r["error"],
                attempts=1,
                latency_s=r["latency_s"],
                prompt_tokens=r["prompt_tokens"],
                completion_tokens=r["completion_tokens"],
            )
        )
    return out


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def summarize(results: List[PerQuestion], label: str) -> Dict[str, Any]:
    n = len(results)
    exec_ok = sum(1 for r in results if r.executed)
    strict_pool = [r for r in results if r.matched_strict is not None]
    relax_pool = [r for r in results if r.matched_relaxed is not None]
    strict_ok = sum(1 for r in strict_pool if r.matched_strict)
    relax_ok = sum(1 for r in relax_pool if r.matched_relaxed)
    latencies = sorted(r.latency_s for r in results)

    def pct(i: float) -> float:
        if not latencies:
            return 0.0
        k = max(0, min(len(latencies) - 1, int(round(i * (len(latencies) - 1)))))
        return latencies[k]

    return {
        "label": label,
        "n": n,
        "execution_accuracy": exec_ok / n if n else 0.0,
        "result_match_strict": (strict_ok / len(strict_pool)) if strict_pool else None,
        "result_match_relaxed": (relax_ok / len(relax_pool)) if relax_pool else None,
        "latency_p50_s": pct(0.50),
        "latency_p95_s": pct(0.95),
        "latency_mean_s": sum(latencies) / n if n else 0.0,
        "total_prompt_tokens": sum(r.prompt_tokens for r in results),
        "total_completion_tokens": sum(r.completion_tokens for r in results),
    }


def print_report(summary: Dict[str, Any], results: List[PerQuestion]) -> None:
    print("\n" + "=" * 80)
    print(f"EVAL: {summary['label']}  (n={summary['n']})")
    print("=" * 80)
    print(f"Execution accuracy   : {summary['execution_accuracy']:.1%}")
    if summary["result_match_relaxed"] is not None:
        print(f"Result match (relaxed): {summary['result_match_relaxed']:.1%}  <- primary quality metric")
    if summary["result_match_strict"] is not None:
        print(f"Result match (strict) : {summary['result_match_strict']:.1%}  (exact column-name + value match)")
    print(
        f"Latency  p50/p95/mean: {summary['latency_p50_s']:.2f}s / "
        f"{summary['latency_p95_s']:.2f}s / {summary['latency_mean_s']:.2f}s"
    )
    print(
        f"Tokens (sum) in/out  : {summary['total_prompt_tokens']} / "
        f"{summary['total_completion_tokens']}"
    )
    print("-" * 80)
    for r in results:
        flag_exec = "OK " if r.executed else "ERR"
        rs = "  " if r.matched_strict is None else ("✓" if r.matched_strict else "✗")
        rl = "  " if r.matched_relaxed is None else ("✓" if r.matched_relaxed else "✗")
        print(
            f"  {r.id} [{flag_exec}] strict={rs} relaxed={rl} "
            f"{r.latency_s:5.2f}s att={r.attempts}  {r.question[:55]}"
        )
    print()


def write_dev_answers(results: List[PerQuestion], out_path: str) -> None:
    payload = {
        r.id: {"sql": r.sql, "answer": r.answer} for r in results
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.evals")
    parser.add_argument(
        "--questions",
        default="data/dev_questions_with_answers.json",
        help="Path to questions JSON (with optional gold_sql/expected_result)",
    )
    parser.add_argument("--db", default="data/Chinook.db")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument(
        "--out",
        default="data/dev_answers.json",
        help="Path to write {id: {sql, answer}} JSON",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Also run the naive single-line prompt with the same model for comparison",
    )
    parser.add_argument(
        "--summary-out",
        default=None,
        help="Optional path to dump per-question + summary metrics as JSON",
    )
    args = parser.parse_args(argv)

    if not os.environ.get("FIREWORKS_API_KEY"):
        print("ERROR: FIREWORKS_API_KEY is not set.", file=sys.stderr)
        return 2

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    print(f"Loaded {len(questions)} questions from {args.questions}")

    print("\nRunning agent...")
    agent_results = evaluate(questions, args.db, args.model, args.max_retries)
    agent_summary = summarize(agent_results, label=f"agent ({args.model})")
    print_report(agent_summary, agent_results)

    write_dev_answers(agent_results, args.out)

    payload: Dict[str, Any] = {
        "agent": {
            "summary": agent_summary,
            "per_question": [r.__dict__ for r in agent_results],
        }
    }

    if args.baseline:
        print("\nRunning baseline (naive single-line prompt)...")
        bl_results = evaluate_baseline(questions, args.db, args.model)
        bl_summary = summarize(bl_results, label=f"baseline-naive ({args.model})")
        print_report(bl_summary, bl_results)
        payload["baseline"] = {
            "summary": bl_summary,
            "per_question": [r.__dict__ for r in bl_results],
        }

    if args.summary_out:
        Path(args.summary_out).write_text(json.dumps(payload, indent=2, default=str))
        print(f"Wrote metrics to {args.summary_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
