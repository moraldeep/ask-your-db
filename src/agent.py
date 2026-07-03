"""Text-to-SQL agent.

Design notes:

- Model: ``accounts/fireworks/models/kimi-k2p6`` (overridable) served
  over Fireworks' OpenAI-compatible inference endpoint via the OpenAI SDK.
- Architecture: single-shot generation + execute-then-retry-on-error
  (up to ``max_retries`` retries) so failed SQL gets a chance to be
  repaired, protecting the sub-3s p50 target.
- Schema delivery: static. We introspect ``sqlite_master`` once at
  startup and bake the full DDL + 3 sample rows per table into the
  system prompt. Generalises to any DB the user plugs in.
- Conversation memory: last N turns (default 3 Q/A pairs) so follow-up
  questions and refinements work in the CLI.
- Output: SQL only (we strip code fences). The CLI / eval layer formats
  the human-readable "answer" deterministically so we avoid a second
  LLM round-trip.
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Iterator, List, Optional

import pandas as pd
from openai import OpenAI, RateLimitError, APIConnectionError, APITimeoutError

from .utils import query_db


def _call_with_backoff(fn, *, max_retries: int = 5, base_delay: float = 1.5):
    """Retry on transient API errors (429 / connection / timeout) with
    exponential backoff. Re-raises non-retryable errors immediately."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except (RateLimitError, APIConnectionError, APITimeoutError) as e:
            if attempt == max_retries:
                raise
            delay = base_delay * (2 ** attempt)
            time.sleep(delay)


DEFAULT_MODEL = "accounts/fireworks/models/kimi-k2p6"
FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"

SYSTEM_PROMPT_TEMPLATE = """You are an expert SQLite analyst. Convert the user's question into a single, syntactically correct SQLite query that answers the question using ONLY the tables and columns shown in the schema below.

Rules:
- Output ONLY the SQL query. No explanation, no markdown, no commentary.
- Use SQLite syntax (e.g. `strftime`, `||` for string concat, `LIMIT`, no `TOP`).
- Quote identifiers only when necessary.
- Prefer explicit JOINs over implicit comma joins.
- Never invent table or column names. If the question cannot be answered with the given schema, return a query that explains the limitation as a single string literal (e.g. `SELECT 'cannot answer: <reason>' AS error`).
- Do not modify data. SELECT statements only.

# Database schema

{schema}

# Example values

{samples}
"""


# ---------------------------------------------------------------------------
# Schema introspection
# ---------------------------------------------------------------------------


def get_create_statements(conn: sqlite3.Connection) -> str:
    """Return the original ``CREATE TABLE`` DDL for every user table."""
    rows = query_db(
        conn,
        "SELECT sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
        return_as_df=False,
    )
    return "\n\n".join(r["sql"].strip() + ";" for r in rows if r["sql"])


def get_sample_rows(
    conn: sqlite3.Connection, n: int = 3, max_col_chars: int = 60
) -> str:
    """Return up to ``n`` sample rows per table, formatted compactly."""
    tables = query_db(
        conn,
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
        return_as_df=False,
    )
    blocks: List[str] = []
    for t in tables:
        name = t["name"]
        try:
            df = query_db(conn, f'SELECT * FROM "{name}" LIMIT {n}', return_as_df=True)
        except sqlite3.Error:
            continue
        if df.empty:
            blocks.append(f"-- {name}: (empty)")
            continue
        df = df.map(
            lambda v: (str(v)[:max_col_chars] + "…")
            if isinstance(v, str) and len(v) > max_col_chars
            else v
        )
        blocks.append(f"-- {name}\n{df.to_csv(index=False).strip()}")
    return "\n\n".join(blocks)


def build_system_prompt(conn: sqlite3.Connection) -> str:
    return SYSTEM_PROMPT_TEMPLATE.format(
        schema=get_create_statements(conn),
        samples=get_sample_rows(conn),
    )


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class AgentResult:
    question: str
    sql: str
    rows: Optional[pd.DataFrame]
    error: Optional[str]
    attempts: int
    latency_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    attempt_history: List[dict] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.error is None and self.rows is not None


# ---------------------------------------------------------------------------
# SQL extraction
# ---------------------------------------------------------------------------


_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_sql(text: str) -> str:
    """Strip code fences / leading commentary and return a single SQL string."""
    text = text.strip()
    m = _FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    text = re.sub(r"^\s*sql\s*[:\-]\s*", "", text, flags=re.IGNORECASE)
    if ";" in text:
        text = text.split(";")[0].strip() + ";"
    return text.strip()


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class TextToSQLAgent:
    """Stateful text-to-SQL agent with retry-on-execution-error."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        model: str = DEFAULT_MODEL,
        max_retries: int = 2,
        history_turns: int = 3,
        temperature: float = 0.0,
        api_key: Optional[str] = None,
    ) -> None:
        self.conn = conn
        self.model = model
        self.max_retries = max_retries
        self.history_turns = history_turns
        self.temperature = temperature
        self.system_prompt = build_system_prompt(conn)
        self._history: List[dict] = []

        api_key = api_key or os.environ.get("FIREWORKS_API_KEY")
        if not api_key:
            raise RuntimeError(
                "FIREWORKS_API_KEY is not set. Export it before running the agent."
            )
        self.client = OpenAI(api_key=api_key, base_url=FIREWORKS_BASE_URL)

    def reset(self) -> None:
        self._history.clear()

    def ask(
        self,
        question: str,
        on_token: Optional["callable"] = None,
    ) -> AgentResult:
        """Answer a single user question. Updates conversation memory on success.

        ``on_token``: optional callback invoked with each streamed text chunk
        from the FIRST attempt only. This lets the CLI show live tokens
        without paying for a second API call.
        """
        start = time.perf_counter()
        messages = self._build_messages(question)
        prompt_tokens = 0
        completion_tokens = 0
        attempts: List[dict] = []
        last_error: Optional[str] = None
        rows: Optional[pd.DataFrame] = None
        sql = ""

        for attempt in range(self.max_retries + 1):
            cb = on_token if attempt == 0 else None
            raw, ptok, ctok = self._chat(messages, on_token=cb)
            prompt_tokens += ptok
            completion_tokens += ctok
            sql = extract_sql(raw)

            try:
                rows = query_db(self.conn, sql, return_as_df=True)
                last_error = None
                attempts.append({"sql": sql, "error": None})
                break
            except (sqlite3.Error, pd.errors.DatabaseError) as e:
                last_error = str(e)
                attempts.append({"sql": sql, "error": last_error})
                if attempt == self.max_retries:
                    break
                messages.append({"role": "assistant", "content": sql})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"That query failed with this SQLite error:\n{last_error}\n"
                            "Fix the query. Output ONLY the corrected SQL."
                        ),
                    }
                )

        latency = time.perf_counter() - start

        if last_error is None:
            self._remember(question, sql)

        return AgentResult(
            question=question,
            sql=sql,
            rows=rows,
            error=last_error,
            attempts=len(attempts),
            latency_s=latency,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            attempt_history=attempts,
        )

    def stream_sql(self, question: str) -> Iterator[str]:
        """Stream the first-attempt SQL for the CLI (no execution / retry).

        Kept for backwards compat / debugging; the preferred path is
        ``ask(..., on_token=callback)`` which only costs one API call.
        """
        messages = self._build_messages(question)
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta

    def _chat(
        self,
        messages: List[dict],
        on_token: Optional["callable"] = None,
    ) -> tuple[str, int, int]:
        """Chat completion. Streams when ``on_token`` is provided."""
        if on_token is None:
            resp = _call_with_backoff(
                lambda: self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                )
            )
            content = resp.choices[0].message.content or ""
            usage = getattr(resp, "usage", None)
            ptok = getattr(usage, "prompt_tokens", 0) or 0
            ctok = getattr(usage, "completion_tokens", 0) or 0
            return content, ptok, ctok

        # Streaming path. Ask Fireworks for usage in the final chunk.
        stream = _call_with_backoff(
            lambda: self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                stream=True,
                stream_options={"include_usage": True},
            )
        )
        parts: List[str] = []
        ptok = ctok = 0
        for chunk in stream:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    parts.append(delta)
                    on_token(delta)
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                ptok = getattr(usage, "prompt_tokens", 0) or 0
                ctok = getattr(usage, "completion_tokens", 0) or 0
        return "".join(parts), ptok, ctok

    def _build_messages(self, question: str) -> List[dict]:
        msgs: List[dict] = [{"role": "system", "content": self.system_prompt}]
        msgs.extend(self._history[-(self.history_turns * 2):])
        msgs.append({"role": "user", "content": question})
        return msgs

    def _remember(self, question: str, sql: str) -> None:
        self._history.append({"role": "user", "content": question})
        self._history.append({"role": "assistant", "content": sql})

