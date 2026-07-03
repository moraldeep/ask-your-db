"""Interactive text-to-SQL CLI.

Run with::

    python -m src.cli

Commands inside the REPL:

- ``exit`` / ``quit`` — leave the session.
- ``reset``           — clear conversation memory.
- ``schema``          — print the database schema.
- anything else       — treated as a natural-language question.

Design notes:

- Streams the SQL token-by-token first (perceived-latency win so the
  tool feels responsive), then executes the *same* question through
  ``agent.ask`` so we get retry-on-error and a clean ``AgentResult``
  with timing / token counts.
- Results are rendered via ``pandas.DataFrame.to_string`` so we don't
  add a dependency (keeps the cost story honest).
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

import pandas as pd
from dotenv import load_dotenv

from .agent import DEFAULT_MODEL, TextToSQLAgent
from .utils import load_db, print_table_schema

load_dotenv()  # Pick up FIREWORKS_API_KEY from .env if present.


BANNER = """\
=======================================================================
 Fireworks Text-to-SQL CLI   (model: {model})
 Type 'exit' or 'quit' to leave. 'reset' clears history. 'schema' prints schema.
=======================================================================\
"""


def _render_rows(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df is None or df.empty:
        return "(no rows)"
    shown = df.head(max_rows)
    text = shown.to_string(index=False)
    if len(df) > max_rows:
        text += f"\n... ({len(df) - max_rows} more rows)"
    return text


def run_repl(
    db_path: str,
    model: str,
    max_retries: int,
    stream: bool,
) -> None:
    conn = load_db(db_path)
    agent = TextToSQLAgent(conn=conn, model=model, max_retries=max_retries)
    print(BANNER.format(model=model))

    while True:
        try:
            question = input("\nask> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue
        lower = question.lower()
        if lower in {"exit", "quit"}:
            break
        if lower == "reset":
            agent.reset()
            print("(conversation history cleared)")
            continue
        if lower == "schema":
            print_table_schema(conn)
            continue

        # Single API call: stream tokens live, then execute + retry on error.
        if stream:
            print("\n-- streaming SQL --")

            def _emit(tok: str) -> None:
                sys.stdout.write(tok)
                sys.stdout.flush()

            result = agent.ask(question, on_token=_emit)
            print()
        else:
            result = agent.ask(question)

        print("\n-- final SQL --")
        print(result.sql)

        if result.ok:
            print("\n-- results --")
            print(_render_rows(result.rows))
        else:
            print(f"\n-- error after {result.attempts} attempt(s) --")
            print(result.error)

        print(
            f"\n[latency={result.latency_s:.2f}s  attempts={result.attempts}  "
            f"tokens in/out={result.prompt_tokens}/{result.completion_tokens}]"
        )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.cli")
    parser.add_argument("--db", default="data/Chinook.db", help="Path to SQLite DB")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Fireworks model id")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument(
        "--no-stream", action="store_true", help="Disable streaming output"
    )
    args = parser.parse_args(argv)

    if not os.environ.get("FIREWORKS_API_KEY"):
        print("ERROR: FIREWORKS_API_KEY is not set.", file=sys.stderr)
        return 2

    run_repl(
        db_path=args.db,
        model=args.model,
        max_retries=args.max_retries,
        stream=not args.no_stream,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
