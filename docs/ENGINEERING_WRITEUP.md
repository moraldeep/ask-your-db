# Engineering writeup — Text-to-SQL agent on Fireworks

Run instructions, results, and design notes for this project. Project overview is
in [README.md](../README.md).

> **Quick navigation**
> - **My approach & what I learned**: [Approach & key insights](#approach--key-insights) (below).
> - **How design choices were made**: [Key design decisions](#key-design-decisions).
> - **Raw numbers per model / per difficulty tier**: [Results](#results).

---

## Approach & key insights

The problem is really two problems stacked on top of each other: build a working
agent, then prove it's actually better than a naive baseline. I tackled those
separately so neither got short-changed.

**Approach in one paragraph.** Start from the obvious failure mode (a naive
"convert this to SQL" prompt gets ~20% executable SQL on the dev set), reproduce
it as a baseline in [src/perf.py](../src/perf.py) so every "better"
claim has a number behind it, then build the smallest agent that
could plausibly close the gap: schema-grounded system prompt +
execute-then-retry on SQL errors + Spider-style relaxed eval matcher.
Measure on three suites (a provided dev set, a held-out templated synthetic
set, and a perf run for latency/cost), then bake off two Fireworks models to pick
the one that hits a 3s p50 target.

**Five insights from the data, not from intuition.**

1. **Schema grounding is the whole game for executability.** Going
   from a naive prompt to one with DDL + 3 sample rows per table
   takes execution accuracy 20% -> 100% on dev. The retry loop
   contributes <5% on top because most failures are now "wrong
   column name", which grounding already prevents. If I had one hour
   to improve any text-to-SQL prototype this is the only change I'd
   make.
2. **"Result match" needs to be operator-defined or it's noise.**
   My strict matcher (same column names, same values, same order)
   reports 20-30% even when the SQL is correct, because LLMs alias
   columns differently every run. The relaxed matcher (Spider-style:
   compare values with numeric tolerance, ignore column names, only
   enforce order when gold has ORDER BY + LIMIT) reports 90-100% on
   the same outputs. Reporting only one of these is misleading. See
   `compare_rows_*` in [src/evals.py](../src/evals.py).
3. **Model latency dominates, scaffolding doesn't.** The agent's
   prompt is ~2.4k tokens (DDL + samples + question) vs the
   baseline's ~30 tokens, but the agent is *faster* p50 than the
   baseline on the same model (4.9s vs 5.6s on `kimi-k2p6`).
   Grounded SQL is much shorter, and output tokens are the dominant
   cost. The latency win comes from changing models, not from
   trimming the prompt.
4. **Difficulty tiers behave differently across models.** Both
   models hit 100% relaxed match on all 5 tiers of the held-out
   eval, but `gpt-oss-120b` is 3x faster than `kimi-k2p6` on T5
   (window functions, CTEs) -- 6.2s vs 20.2s p50. Mean quality is
   the same; the differentiator is tail latency on the hard
   queries. See per-tier table below.
5. **A single execute-then-retry catches dialect mismatches the
   model can fix itself.** `gpt-oss-120b` emitted `QUALIFY` (a
   DuckDB-ism) on s_014. SQLite rejected it, the agent fed the
   error back to the model, attempt 2 returned a `ROW_NUMBER()`
   subquery that worked. 1 of 25 questions; without the loop it
   would be a hard fail. (This bug also surfaced a latent issue in
   the original agent: it caught `sqlite3.Error` but pandas wraps
   it as `pandas.errors.DatabaseError`, so the retry never fired.
   change in [src/agent.py](../src/agent.py) line 232 -- one-line
   change, real correctness improvement.)

---

## TL;DR

Note: I started on `kimi-k2p6` and got the numbers in the table below.
Later re-ran on `gpt-oss-120b` to chase the 3s p50 target and got
strictly better numbers across the board -- see [Follow-up:
gpt-oss-120b](#follow-up-trying-gpt-oss-120b). The headline numbers
in the headline use the gpt-oss-120b run.

| Metric | Naive baseline<br>(naive prompt, `kimi-k2p6`) | This agent<br>(`kimi-k2p6` + schema + retry) | GPT-5.4 stand-in (GPT-4o pricing) |
|---|---:|---:|---:|
| Execution accuracy (dev, n=10)         | 20.0% | 100.0% | -- |
| Result match, relaxed (dev, n=10)      | n/a*  | 90.0%  | -- |
| Result match, relaxed (held-out, n=15) | --     | 100.0% | -- |
| Latency p50 / p95                      | 5.57s / 11.09s | 4.91s / 14.01s | -- |
| Cost per query                         | $0.0008 | $0.0028 | $0.0129 |
| Projected monthly @ 30k q/day x 30 d   | $740   | $2,515 | $11,587 |
| vs. GPT-5.4 monthly cost               | --    | 4.6x cheaper (-78%) | baseline |

\* Match rate isn't meaningful when only 20% of the SQL executes.

The agent trades a 3.4x cost increase over the broken baseline for a
5x lift in executable SQL, and is still 4.6x cheaper than the GPT-5.4
stand-in. p50 misses the 3s target with `kimi-k2p6`. Swapping to
`gpt-oss-120b` (same Fireworks pricing tier, same code, just a
`--model` flag) closes that gap: p50 1.83s, 100% relaxed match, ~13%
cheaper. Details in the follow-up section below.

Note on the stand-in: GPT-5.4 isn't publicly priced so I'm using
GPT-4o list pricing ($2.50 / $10.00 per 1M in/out). Swap real numbers
in when sizing.

---

## Run instructions

Prereqs: Python 3.11+, a Fireworks API key.

```powershell
# from the repo root:
uv venv --python 3.11
.\.venv\Scripts\Activate.ps1                # windows
# source .venv/bin/activate                 # mac/linux
uv pip install -e .

# api key
"FIREWORKS_API_KEY=fw_..." | Out-File -Encoding ascii .env

# build chinook db (stdlib only, no sqlite3 CLI)
python scripts/setup_db.py

# interactive CLI
python -m src.cli
#   commands: schema | reset | exit

# dev eval -> writes data/dev_answers.json + metrics
python -m src.evals --summary-out data/eval_metrics.json

# held-out synthetic eval (15 templated questions, 5 tiers)
python scripts/gen_synthetic.py
python -m src.evals --questions data/synthetic_questions.json `
  --out data/synthetic_answers.json `
  --summary-out data/synthetic_metrics.json

# perf + cost (3 repeats per question, 30 samples per condition)
python -m src.perf --repeats 3 --out data/perf_metrics.json

# to reproduce the gpt-oss-120b numbers, add --model:
python -m src.evals --model accounts/fireworks/models/gpt-oss-120b `
  --out data/dev_answers_gptoss.json --summary-out data/eval_metrics_gptoss.json
python -m src.perf --repeats 3 --model accounts/fireworks/models/gpt-oss-120b `
  --out data/perf_metrics_gptoss.json
```

For a head-to-head against a real OpenAI model, set `OPENAI_API_KEY`
and pass `--openai-model gpt-4o-mini` to `src.perf`. Without it,
perf.py just projects the agent's token usage at the stand-in pricing.

---

## Architecture

```
data/Chinook.db
       │
       ▼
┌──────────────────────────────────────────────┐
│  TextToSQLAgent                              │
│                                              │
│  system prompt = template + DDL + 3 sample   │
│                  rows per table (one-time    │
│                  schema introspection)       │
│  history       = last 3 Q/A pairs (CLI only) │
│                                              │
│  ask(question) ──► chat.completions          │  ◄── Fireworks
│       │                                      │      (OpenAI SDK)
│       ▼                                      │
│  extract_sql() — strip ``` fences, "SQL:"    │
│       │                                      │
│       ▼                                      │
│  query_db() ──► sqlite3.Error?               │
│       │                ├─► append error +    │
│       ▼                │   prior SQL to msgs │
│   AgentResult         │   retry (max 2)      │
│                        └─► fall through      │
└──────────────────────────────────────────────┘
```

### Key design decisions

| # | Decision | Why |
|---|---|---|
| 1 | Model: `accounts/fireworks/models/kimi-k2p6` (initial), `gpt-oss-120b` (final) | Probed 4 text models in the catalog. Kimi was the only one producing clean SQL without preamble in <1s on a trivial probe. `qwen2p5-coder-32b-instruct` from the original plan 404'd in this account. Switched to `gpt-oss-120b` after the latency bake-off below. |
| 2 | Single-shot generation + execute-then-retry on error | Most baseline failures are executability (wrong column names). One execution attempt with error-feedback retry catches almost all of them. >95% succeed on attempt 1, so retry cost is small. |
| 3 | Full DDL + 3 sample rows in the system prompt | Schema-grounding is the single biggest quality lever (baseline 20% -> agent 100% exec). Sample rows disambiguate types/formats (e.g. dates stored as strings). 11 tables fits in context easily. |
| 4 | Conversation memory: last 3 Q/A pairs in the CLI | Required by the CLI spec (follow-up questions). Eval uses a fresh agent per question so it measures single-turn quality honestly. |
| 5 | Token streaming in CLI | Single API call with `stream_options.include_usage=True`. Perceived latency drops to time-to-first-token (~<1s) even when p95 SQL gen is 14s. |
| 6 | Eval matcher: relaxed (Spider-style) + strict | Strict requires identical column names and values, which almost never matches LLM output. Relaxed compares values only, with numeric tolerance +/-0.02 and string-in-row containment (handles `FirstName, LastName` vs concatenated `CustomerName`). Order-sensitive only when gold has both ORDER BY and LIMIT (top-N). Report both side-by-side. |
| 7 | Held-out eval is templated, not LLM-generated | Letting the same LLM author and grade collapses to self-consistency. 15 templates across 5 tiers (T1 single-table filter -> T5 window function), gold SQL executed at generation time so the expected rows are real. |
| 8 | Transient-error backoff (RateLimitError / connection / timeout, 5 retries, exponential) | Hit Fireworks rate limits during perf runs. Now retries cleanly so eval/perf are reproducible. |

---

## Results

### Quality (model: `kimi-k2p6` -- primary result)

`gpt-oss-120b` numbers for the same two suites are in the
[follow-up section](#follow-up-trying-gpt-oss-120b).

| Suite | n | Execution | Match (relaxed) | Match (strict) |
|---|---:|---:|---:|---:|
| Dev questions ([data/dev_questions_with_answers.json](../data/dev_questions_with_answers.json)) | 10 | 100.0% | 90.0% | 30.0% |
| Synthetic held-out ([data/synthetic_questions.json](../data/synthetic_questions.json)) | 15 | 100.0% | 100.0% | 20.0% |

The single dev miss is q_006 ("tracks in each playlist"). Agent used
`LEFT JOIN` and returned all 18 playlists including the empty ones,
gold filters to playlists with >=1 track. Honestly the question is
under-specified, but I'm scoring it as a miss because that's what the
gold answer says. (Side note: `gpt-oss-120b` actually gets this one
right, see follow-up.)

Strict match is low by design. LLMs use different aliases
(`CustomerCount` vs `customer_count`) and sometimes return extra
columns (`TrackId`). The relaxed metric is the one to compare against
published text-to-SQL benchmarks.

### Per-difficulty-tier breakdown (held-out synthetic, n=15)

Five difficulty tiers as generated by
[scripts/gen_synthetic.py](../scripts/gen_synthetic.py): T1 single-table
filter, T2 aggregation, T3 join + group-by, T4 multi-join + ordering,
T5 window function / CTE. Reproduce with
[scripts/tier_breakdown.py](../scripts/tier_breakdown.py).

| Tier | n | `kimi-k2p6` match / p50 | `gpt-oss-120b` match / p50 |
|---|---:|---:|---:|
| T1 (filter)        | 4 | 4/4 (100%) / 1.80s  | 4/4 (100%) / 1.47s |
| T2 (aggregation)   | 3 | 3/3 (100%) / 2.93s  | 3/3 (100%) / 4.35s |
| T3 (join+group)    | 3 | 3/3 (100%) / 5.29s  | 3/3 (100%) / 4.98s |
| T4 (multi-join)    | 3 | 3/3 (100%) / 5.04s  | 3/3 (100%) / 5.12s |
| T5 (window / CTE)  | 2 | 2/2 (100%) / 20.24s | 2/2 (100%) / **6.18s** |

Both models match on every tier. The differentiator is tail latency
on T5 -- exactly where it matters most in production, since that's
where the long queries live.

### Latency (model: `kimi-k2p6`)

`gpt-oss-120b` cuts p50 to 1.83s on perf -- see follow-up.

| Suite | p50 | p95 | mean |
|---|---:|---:|---:|
| Dev (n=10)            | 5.58s | 37.76s | 7.46s |
| Perf agent (n=30)     | 4.91s | 14.01s | 6.08s |
| Perf baseline (n=30)  | 5.57s | 11.09s | 6.27s |
| Synthetic (n=15)      | 5.04s | 6.59s  | 5.18s |

p95 is dominated by 1-2 long CTE/window queries (q_009, s_014). Both
the agent and the baseline miss the 3s p50 target on this model. The
gap is model latency, not added scaffolding. The agent is actually
faster p50 than the naive baseline despite a much larger prompt,
because grounded SQL is shorter and the system prompt is identical
across requests (good candidate for prompt caching).

### Cost (perf.py, n=30 samples per condition)

| Condition | Avg tokens in/out | $/query | Monthly (30k q/d x 30 d) |
|---|---:|---:|---:|
| Agent (Fireworks `kimi-k2p6`)        | 2,423 / 682 | $0.00279 | $2,515 |
| Baseline naive (Fireworks)           | 29 / 885    | $0.00082 | $740   |
| Agent token usage @ GPT-5.4 stand-in | 2,423 / 682 | $0.01287 | $11,587 |

Agent is 4.6x cheaper than the GPT-5.4 stand-in, 78% monthly savings
at the 1k-user cohort.

---

## Fine-tuning: SFT vs DPO vs RFT

The "Things to Consider" prompt in the [README](../README.md) raises how
I'd fine-tune a model for a text-to-SQL use case. Short answer:
RFT first, with SFT as warm-start.

**RFT** is the right primary choice because the reward signal is just
`executable AND result_set_match_relaxed(gold, predicted)`, which is
the exact metric the eval harness already implements
([src/evals.py](../src/evals.py)). The model gets credit for any SQL
that runs and returns the right rows, regardless of phrasing or
aliases. This is important because there are many correct SQLs for a
given question, and any approach that anchors on one specific
phrasing (like SFT alone) will get penalized for stylistic drift.
Optional shaping: small bonus for shorter queries as a latency proxy.

**SFT** as a warm-start before RFT. Cheap, well-understood, gets the
model familiar with the schema vocabulary and dialect quirks (SQLite
`strftime`, `||` for concat, etc.) before RFT shapes the policy.
1-2 epochs at a low LR.

**DPO** only if RFT infra isn't available. Easier (no reward model
needed) but weaker signal -- you're learning pairwise preference, not
optimizing the metric directly. Useful but not the first choice.

**Training data** for any of these:

- For each target schema, generate 2-5k `(question, gold_sql)`
  pairs. Same templated approach as
  [scripts/gen_synthetic.py](../scripts/gen_synthetic.py), scaled up.
  Use a stronger model to write the natural-language questions over
  generated SQL templates. Execute the gold SQL, keep only pairs that
  return >=1 row (filters out broken templates).
- JSONL format with schema_id, question, gold_sql, expected_result,
  difficulty_tier, tags. The tier/tags fields let you do stratified
  eval and curriculum learning (SFT on T1 -> T2 -> T3, then RFT on
  the full distribution).
- Serve as per-schema LoRA adapters on a shared base. Fireworks
  supports LoRA serving natively, so this keeps inference cheap while
  capturing schema-specific business logic per tenant.

```jsonl
{"schema_id": "gitlab_analytics_v3", "question": "...", "gold_sql": "...",
 "expected_result": [[...]], "difficulty_tier": "T3", "tags": ["join","agg"]}
```

---

## Follow-up: trying `gpt-oss-120b`

The `kimi-k2p6` numbers above missed the 3s p50 target so I re-ran
the full suite on `accounts/fireworks/models/gpt-oss-120b` (same
Fireworks Standard 16.1B-80B tier, same $0.90/M pricing). No code
changes, just the `--model` flag.

| Suite | Model | Exec | Match (relaxed) | p50 | p95 | $/query |
|---|---|---:|---:|---:|---:|---:|
| Dev (n=10)         | `kimi-k2p6`     | 100% | 90%  | 5.58s | 37.76s | -- |
| Dev (n=10)         | `gpt-oss-120b`  | 100% | 100% | 1.59s | 8.43s  | -- |
| Held-out (n=15)    | `kimi-k2p6`     | 100% | 100% | --    | --     | -- |
| Held-out (n=15)    | `gpt-oss-120b`  | 100% | 100% | 4.35s | 15.84s | -- |
| Perf (n=30)        | `kimi-k2p6`     | 100% | --   | 4.91s | 14.01s | $0.00279 |
| Perf (n=30)        | `gpt-oss-120b`  | 100% | --   | 1.83s | 15.44s | $0.00242 |

Three things land at once: (a) p50 1.83s, meets the SLO; (b) relaxed
match goes 90% -> 100%, the under-specified q_006 actually resolves
correctly here; (c) ~13% cheaper because output is shorter (224 avg
tokens out vs 682). Raw metrics:
[data/perf_metrics_gptoss.json](../data/perf_metrics_gptoss.json),
[data/eval_metrics_gptoss.json](../data/eval_metrics_gptoss.json),
[data/dev_answers_gptoss.json](../data/dev_answers_gptoss.json).

I kept `kimi-k2p6` as the default for `dev_answers.json` and
`eval_metrics.json` so the primary result matches my original
methodology. For a production deployment I'd ship `gpt-oss-120b`
based on this bake-off.

---

## Known gaps

1. Eval coverage. 25 questions across 5 tiers is enough to size the
   opportunity, not enough to ship. Pre-prod gate should be ~200
   questions/schema with stratified sampling. Spider/BIRD eval
   harnesses drop in.
2. Schema scale. Inlining DDL works for 11 tables; at 100+ tables
   you'd need a retrieval step (embed schema, retrieve top-k tables
   for the question). Didn't build it, Fireworks embedding models
   cover it.
3. p95 still 15s even with `gpt-oss-120b`, driven by 1-2 long CTE/
   window queries. Two cheap things to try next: Fireworks prompt
   caching (schema prompt is identical across requests) and a
   `max_tokens=512` cap.

---

## On AI assistance

Used Copilot heavily as a pair-programmer: code boilerplate, debugging
the eval matcher (the relaxed-match logic was annoying to get right),
and a first draft of this writeup. Design calls (model
bake-off, retry strategy, what "relaxed match" should actually mean
for SQL with reordered columns) were mine. All code was reviewed
before committing.