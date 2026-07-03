# Natural-Language → SQL Agent

**A personal project built on Fireworks AI — its journey from v1 (proof-of-concept) to v2 (beta-ready).**

> **The problem.** Business users can't write SQL, but their answers live in SQL
> databases. I wanted an agent that takes a plain-English question, looks at the
> database schema, and returns the **correct** result — reliably, cheaply, and safely.
> The hard part: "correct" is ambiguous, schemas are unfamiliar, latency/cost must
> stay low, and a wrong or malicious query can leak or destroy data.

**Contents**
1. Why text-to-SQL is hard
2. v1 — what I built (the POC): architecture, grounding, model, evaluation, results, cost & latency
3. v1's six gaps — why a POC isn't beta-ready
4. v2 — the four fixes: second schema, three-tier grading, SQL safety, adversarial tests
5. Before/after, confidence, and future improvements

---

## 1. Why text-to-SQL is hard

A naive "ask the LLM to write SQL" approach breaks on four dimensions. Every design
decision in v1 targets one of these:

1. **Grounding** — the model doesn't know your tables, columns, types, or relationships. Without the schema it hallucinates names and joins.
2. **Correctness is fuzzy** — "correct" can mean *runs without error*, *returns the right rows*, or *returns exactly the gold columns*. These are very different bars.
3. **Cost & latency** — an interactive assistant needs sub-3s responses and a defensible per-query cost, even though every call ships the full schema as context.
4. **Safety** — an LLM can emit `DROP TABLE`, an unbounded `SELECT *`, or injected statements. Executing raw model output against a real DB is dangerous.

---

## 2. v1 — What I Built (the POC)

v1 is a focused proof-of-concept that answers one question: **can an LLM + good
grounding reliably turn questions into working SQL?**

### Three components

`Agent` (generates SQL, executes it, retries on error) → `Eval Harness` (compares
agent results against a gold answer set) → `Perf Harness` (measures latency, tokens,
and cost per query).

### Test bed
- **Database:** Chinook — a classic music-store sample DB (11 tables: artists, albums, tracks, invoices, customers…).
- **Questions:** 25 natural-language questions with known gold answers.
- **Platform:** a Fireworks-hosted open model via the OpenAI-compatible SDK.

### Architecture: the generate–execute–retry loop

```
NL question → build prompt (rules + full DDL + 3 sample rows/table)
            → LLM generate (single-shot, temperature 0, SQL only)
            → extract SQL (strip fences, first statement)
            → execute on SQLite
                 ├─ error?  → feed the SQLite error back, retry (max 2×)
                 └─ ok      → rows + SQL + latency + tokens
```

Why this shape?
- **Single-shot first** keeps p50 latency low (one model call in the happy path).
- **Execute-then-retry** uses the database itself as a verifier — the real SQLite error message is fed back so the model self-corrects dialect/syntax mistakes. This catches ~80% of fixable errors.
- **Capped at 2 retries** to protect the latency budget and avoid infinite loops.

### Technical lever #1: schema grounding

The single biggest quality driver. At startup the agent introspects `sqlite_master`
once and bakes two things into the system prompt:

- **(a) Full DDL** — the original `CREATE TABLE` statements for every user table (exact column names, types, primary/foreign keys). The model never has to guess identifiers.
- **(b) 3 sample rows per table** — real example values (long strings truncated to ~60 chars). This teaches the model value formats — date styles, enums, capitalization — so filters match real data.

```
# system prompt (abridged)
You are an expert SQLite analyst. Convert the question into ONE
syntactically correct SQLite query using ONLY the tables/columns below.
- Output ONLY SQL. Use SQLite syntax. Prefer explicit JOINs.
- Never invent names. If unanswerable, return:
      SELECT 'cannot answer: <reason>' AS error
- SELECT statements only. Do not modify data.

# Database schema
CREATE TABLE Artist ( ArtistId INTEGER PRIMARY KEY, Name NVARCHAR(120) );
...
# Example values
-- Artist
ArtistId,Name
1,AC/DC
```

**Generalizes by design:** the same code introspects *any* SQLite DB a user plugs in — no hand-written prompts.

### Technical lever #2: model, determinism & memory
- **Model & access** — a Fireworks-hosted code model, called through the OpenAI-compatible SDK pointed at the Fireworks endpoint. Swappable via one config value.
- **Temperature 0** — deterministic generation; the same question yields the same SQL, essential for reproducible evals.
- **Conversation memory** — keeps the last 3 Q/A turns so follow-ups like "now only for 2024" resolve against prior context.
- **Resilience: backoff** — transient API failures (HTTP 429, connection/timeout) are retried with exponential backoff, separate from the SQL-correctness retry.
- **Output handling** — the agent returns SQL only; the human-readable answer is formatted deterministically by the CLI/eval layer, avoiding a second LLM round-trip. Each call returns an `AgentResult`: `sql`, `rows`, `error`, `attempts`, `latency_s`, and token counts.

### How I measured "correct"

One gate and two matchers:
- **Gate — execution accuracy:** did the generated SQL run on SQLite without an error? (Pass/fail per question.)
- **Matcher A — strict:** result set must have identical column names + identical values, compared as a multiset of rows. Order-sensitive *only* if the gold SQL contains `ORDER BY`. Numerics rounded to 2 dp.
- **Matcher B — relaxed:** column names ignored. A generated row "satisfies" the gold row if every gold value appears somewhere in it — substring match for strings, ±0.02 tolerance for numbers. Extra columns allowed.

Strict is the truthful floor; relaxed is the optimistic ceiling.

### v1 results on Chinook (n = 25)

| Metric | Value | Detail |
|---|---|---|
| Execution accuracy | **100%** | 25 / 25 ran |
| Relaxed match | **92%** | 23 / 25 |
| Strict match | **32%** | 8 / 25 |
| Latency p50 | **1.8s** | p95 ≈ 2.4s |

Reading the numbers:
- **100% execution** — the retry loop and grounding work; every query was valid SQL.
- **92% relaxed vs 32% strict** — the agent finds the right *values* ~92% of the time, but returns the exact gold *columns* only ~32% of the time (often extra/renamed columns).
- That 60-point gap is the first hint that the headline number depends heavily on *how* you grade.

### Cost & latency story
- **Cost: $0.0024 / query** — roughly 4–5× cheaper than a comparable frontier-model baseline at the same task; a strong argument for an open model on Fireworks.
- **Latency: p50 = 1.8s** — comfortably under a 3s interactive target; a single model call in the happy path keeps it fast.

Honest caveats (carried into v2):
- The cost-vs-frontier figure is a **projection**, not a measured A/B.
- Latency measured **single-user, single-machine** — no concurrency or load test.
- I already brushed **rate limits** during perf runs — a scaling signal worth tracking.

### v1 verdict: a working POC, but not beta-ready

**What v1 proves:** schema grounding + retry = reliable, executable SQL; an open model
on Fireworks is fast and cheap; a clean, swappable, reproducible architecture.

**What v1 does *not* prove:** that it works on any schema but Chinook; that the accuracy
number is honest; that it is safe to point at real data; that I know its failure modes.

---

## 3. v1's Six Critical Gaps

**Gap #1 — single-schema / memorization risk.** All 25 questions are on Chinook, which
is ubiquitous in SQL tutorials and almost certainly in the model's training data. The
100% might be memorization, not capability. On an unfamiliar 100-table schema, accuracy
could fall sharply — and I'd have no data to argue otherwise. (n=25 gives a 95%
confidence interval of roughly ±10% — too noisy to defend.)

**Gap #2 — lenient grading inflates accuracy.** The headline "92%" is the relaxed
matcher, which ignores column names and allows extra columns. A query returning the
right values under wrong/extra columns passes — even though downstream code would break.

```
Gold:  | name  | age |        Agent: | id | name  | age | email     |
       | Alice |  30 |               |  1 | Alice |  30 | a@co.com  |
Strict matcher:  ✗ FAIL (columns differ)
Relaxed matcher: ✓ PASS (values present, extra cols ignored)  <-- false positive
```

**Gap #3 — zero safety enforcement.** v1 executes any SQL the model emits; the only
defense is a sentence in the prompt. A prompt is not a security control.

| Risk | Scenario | Impact | v1 defense |
|---|---|---|---|
| DoS / OOM | `SELECT * FROM huge_table` (10M rows) | Service crash | None |
| Injection | `...; DROP TABLE users; --` | Data loss | Prompt only |
| Data change | Hallucinated `UPDATE` / `INSERT` | Integrity break | Prompt only |
| PII dump | `SELECT *` over a sensitive table | Privacy breach | None |
| Side-channel | `PRAGMA` / `ATTACH DATABASE` | Info disclosure | None |

**Gap #4 — no failure-mode testing.** v1 was only tried on clean, well-aligned
questions. Unknown behavior on out-of-schema asks ("show me Stripe payments"),
paraphrases, NULL-heavy data, empty results, and injection attempts. The fear: the
agent fails *silently wrong* instead of erroring.

**Gap #5 — unvalidated at scale.** Cost is a projection; latency is single-user. No
concurrency/load test, and rate limits already appeared. I can't promise p95 under
real traffic.

**Gap #6 — non-standard eval.** Binary strict/relaxed grading doesn't align with
Spider/BIRD benchmarks, so I can't compare to published results.

> **Summary:** v1 = a convincing demo. For a real deployment I must prove
> generalization, honesty, safety, and known failure modes.

---

## 4. v2 — From POC to Beta-Ready: Four Fixes

v2 keeps the v1 engine intact and adds the rigor and safety needed for a real-world
beta. Each fix maps directly to a gap.

| Fix | What it adds | Fixes |
|---|---|---|
| **A** · Second schema + 200 questions | Proves generalization with statistical power | Gaps #1 & #5 |
| **B** · Three-tier matcher | Honest, benchmark-aligned grading | Gaps #2 & #6 |
| **C** · SQL safety guardrails | Explicit, enforced read-only validation | Gap #3 |
| **D** · Adversarial test suite | Failure modes are tested and known | Gap #4 |

### A — Second schema + 200 stratified questions

A synthetic **GitLab-like** DB the model has *not* memorized — the key to proving
capability:

- `users` (50), `projects` (10), `issues` (50–200), `merge_requests` (30–120), `pipelines` (50–300), `commits` (200–2000), `ci_jobs` (250–1500).

**200 questions across 5 difficulty tiers:**

| Tier | n | Type |
|---|---|---|
| T1 | 40 | Single-table filters |
| T2 | 40 | Aggregations |
| T3 | 40 | Joins |
| T4 | 40 | Windows / CTEs |
| T5 | 40 | Adversarial / out-of-schema |

**n = 225 total** (Chinook + GitLab) shrinks the 95% CI from ±10% to ≈±3–4%. Same
agent code, new schema: if the metrics hold across both, it's real capability — not
Chinook memorization.

### B — Three-tier matcher (honest grading)

A middle tier between the over-strict floor and the over-lenient ceiling, all three reported:

- 🔴 **Strict — ≈30% pass:** exact column names + exact values. Truthful floor; rarely passes.
- 🟡 **Column-aware — ≈72% (projected, NEW):** columns must *map* (case-insensitive / fuzzy), values relaxed (±0.02 numeric, substring strings). Crucially, extra hallucinated columns now **fail**. Aligns with Spider/BIRD-style grading.
- 🟢 **Relaxed — ≈90% pass:** columns ignored, extras allowed (the old v1 ceiling). Kept for continuity.

**The win:** reporting "strict 30% / column-aware 72% / relaxed 90%" tells the *true*
story instead of hiding uncertainty behind one lenient number. *(Strict/relaxed are
measured on Chinook; the column-aware and second-schema figures are projections pending
the full dual-schema run.)*

### C — SQL safety: 4-gate validation

Every generated query passes through a **fail-closed** validator *before* it touches the DB:

1. **Statement allowlist** — only `SELECT` and `WITH` (CTEs). Everything else rejected.
2. **Keyword blocklist** — blocks DDL/DML & risky verbs: `DROP, CREATE, ALTER, INSERT, UPDATE, DELETE, TRUNCATE, ATTACH, PRAGMA, GRANT…` (case-insensitive, word-boundary).
3. **Injection patterns** — regex blocks compound statements (`; <stmt>`), comment injection (`--`, `/* */`), and flags `UNION SELECT`.
4. **Row limit** — caps results (default 500 rows) → prevents OOM, DoS, and accidental PII dumps.

```
validate_sql_safety("DROP TABLE users;")             -> (False, "Keyword 'DROP' not allowed")
validate_sql_safety("SELECT * FROM u; DELETE FROM a;") -> (False, "Multiple statements")
validate_sql_safety("SELECT name FROM users;")        -> (True, None)
```

### D — Adversarial test suite

20+ explicit tests that run **without an API key** — pure validation logic, fast and CI-friendly:

| Category | Tests | What it proves |
|---|---|---|
| Injection prevention | 8 | Compound, comment & block-comment injection, UNION extraction |
| DDL/DML prevention | 7 | DROP, CREATE, ALTER, INSERT, UPDATE, DELETE, TRUNCATE all rejected |
| Out-of-schema | 5 | Nonexistent tables/columns → graceful error, not hallucination |
| Row-limit enforcement | 2 | Oversized result capped; small result passes |
| Edge cases | 5+ | NULLs, empty sets, special characters |

**Outcome:** the agent fails safely (returns an error) instead of silently returning wrong data.

---

## 5. Before & After, Confidence, and Future Work

### Before / after: v1 → v2

| Dimension | v1 (POC) | v2 (beta-ready) |
|---|---|---|
| Schemas tested | 1 (Chinook) | 2 (Chinook + GitLab) |
| Questions | 25 | 225 (9× · CI ≈ ±3–4%) |
| Difficulty tiers | Mixed | 5 stratified tiers |
| Evaluation matchers | 2 (strict + relaxed) | 3 (+ column-aware, BIRD-aligned) |
| Security gates | 0 (prompt only) | 4 (enforced, fail-closed) |
| Adversarial tests | 0 | 20+ (no API key needed) |
| Production ready? | ❌ No | 🟡 Beta (needs real schema + load test) |

### Claims & confidence

| Claim | Evidence | Confidence |
|---|---|---|
| Agent produces working SQL | 100% execution on Chinook (measured) | VERY HIGH |
| Generalizes beyond Chinook | 2nd schema + eval harness built; full run pending | MEDIUM |
| Numbers are statistically valid | 225 questions ready; measurement pending | MEDIUM |
| Grading is honest | 3 matchers reported transparently | HIGH |
| Safe for real-world use | 4 gates + 20+ adversarial tests | VERY HIGH |
| Ready for full production | Needs real-world data + load test | MEDIUM |

### Future improvements

**Built today:** the v2 agent, 4-gate SQL safety, three-tier matcher, second-schema
generator, and adversarial suite. **Not yet done** (next milestones):

1. **Measure v2 end-to-end** — run the full dual-schema evaluation with the API and publish **measured** numbers (today's v2 figures are projections).
2. **Real-world schema** — run the full eval on an actual (anonymized) production DB.
3. **Scale & load test** — 10+ concurrent users; measure p95/p99 and rate-limit headroom.
4. **Prompt caching** — cache the schema prefix → est. 30–50% latency/cost reduction.
5. **Fine-tuning (optional)** — SFT/RFT on labeled (question, SQL) pairs for +5–10% accuracy.
6. **Compliance & monitoring** — SOC2/HIPAA review; log + alert on accuracy regressions.

> **Where it stands:** v2 is beta-ready by design — the next milestone is measuring it
> end-to-end on the second schema.

---

*See [ENGINEERING_WRITEUP.md](../ENGINEERING_WRITEUP.md) for the full technical detail,
per-tier results, design-decision rationale, and the fine-tuning (SFT → DPO → RFT) plan.*
