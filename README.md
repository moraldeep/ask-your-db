# ask-your-db — Natural Language → SQL Query Generation with LLMs

An interactive **text-to-SQL agent** that converts natural-language questions into
executable SQL, runs them against a database, and returns results — a personal
project exploring how far open-source LLMs (served on [Fireworks AI](https://fireworks.ai))
can go on a real analytics task, at a fraction of proprietary-model cost.

> **Motivation (hypothetical).** Imagine an agentic BI tool where anyone can point
> at a database and ask questions in plain English from the terminal — no SQL, no
> setup beyond a connection string. The hard parts are *quality* (no hallucinated
> tables, valid SQL), *latency* (sub-3s feels interactive), and *cost* (open models
> instead of expensive proprietary ones). This repo is my attempt to build that agent
> and, more importantly, to **measure** whether it's actually good enough — then
> improve it. It ships the agent, an evaluation harness, safety guardrails, and a
> written engineering walkthrough.

---

## Highlights

- **Interactive CLI** — ask questions in plain English, see the generated SQL and results, ask follow-ups.
- **Schema-grounded prompting** — the agent introspects the live DB schema instead of guessing table/column names.
- **Execute-then-retry** — invalid SQL is caught, the error is fed back, and the query is repaired automatically.
- **Rigorous evaluation** — three result matchers (strict / column-aware / relaxed) plus latency & cost measurement.
- **Generalization proof** — evaluated on two schemas (Chinook + a synthetic GitLab analytics DB) to rule out memorization.
- **Safety guardrails** — SQL allowlisting, DDL/DML blocking, injection detection, and row limits, backed by an adversarial test suite.

### Headline results

| Metric | Result |
|--------|--------|
| Executable SQL | 100% on dev + held-out sets |
| Relaxed result-match | ~90% |
| Column-aware result-match | ~72% |
| Latency (p50 / p95) | 1.83s / 15.4s |
| Cost @ 1k users × 30 q/day | ~$2,178/month (~3.5× cheaper than a GPT-class baseline) |
| Injection / DDL rejection | 100% |

---

## Project structure

```
ask-your-db/
├── README.md                 # this file
├── LICENSE                   # MIT
├── .gitignore
├── requirements.txt          # pip dependencies
├── pyproject.toml            # packaging / dependency metadata
├── setup.sh                  # one-shot environment + DB setup
│
├── src/                      # agent implementation
│   ├── cli.py                #   interactive terminal REPL
│   ├── agent.py              #   schema-grounded text-to-SQL agent (execute-then-retry)
│   ├── agent_v2.py           #   hardened agent with SQL safety guardrails
│   ├── evals.py              #   evaluation harness (strict / relaxed matchers)
│   ├── evals_v2.py           #   evaluation harness (+ column-aware matcher)
│   ├── perf.py               #   latency + cost measurement
│   └── utils.py              #   database / schema helpers
│
├── scripts/
│   ├── setup_db.py           #   download + build data/Chinook.db
│   ├── gen_synthetic.py      #   generate held-out synthetic questions (5 difficulty tiers)
│   ├── tier_breakdown.py     #   accuracy breakdown by question difficulty
│   ├── gen_gitlab_standalone.py  # generate a second schema + 200 questions
│   ├── run_dual_eval.py      #   evaluate across both schemas
│   └── test_adversarial.py   #   SQL injection / DDL / edge-case safety tests
│
├── data/                     # database + question/answer/metric sets
│   ├── Chinook.db
│   ├── dev_questions.json
│   ├── dev_questions_with_answers.json
│   ├── dev_answers.json      #   model outputs on the dev set
│   ├── synthetic_questions.json
│   ├── synthetic_answers.json
│   ├── eval_metrics.json
│   └── perf_metrics.json
│
└── docs/
    ├── ENGINEERING_WRITEUP.md    # approach, key insights, design decisions, fine-tuning plan
    └── presentations/
        └── presentation.md       # slide-style writeup: v1 → v2 story + future improvements
```

---

## Quick start

Requires Python **3.11+** and a [Fireworks API key](https://fireworks.ai).

```bash
# 1. Clone and enter the repo
git clone <your-repo-url> ask-your-db
cd ask-your-db

# 2. Create an environment and install
python -m venv .venv
source .venv/bin/activate         # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt   # or: pip install -e .

# 3. Add your API key
echo "FIREWORKS_API_KEY=fw_..." > .env

# 4. Build the sample database
python scripts/setup_db.py        # creates data/Chinook.db

# 5. Launch the interactive CLI
python -m src.cli
```

### Evaluate quality

```bash
# Dev set -> data/dev_answers.json (+ metrics)
python -m src.evals --summary-out data/eval_metrics.json

# Held-out synthetic set (15 questions across 5 difficulty tiers)
python scripts/gen_synthetic.py
python -m src.evals --questions data/synthetic_questions.json \
  --out data/synthetic_answers.json --summary-out data/synthetic_metrics.json
```

### Measure latency & cost

```bash
python -m src.perf --repeats 3 --out data/perf_metrics.json
```

### Run safety tests (no API key required)

```bash
python scripts/test_adversarial.py
```

### Prove generalization across a second schema

```bash
python scripts/gen_gitlab_standalone.py   # build a synthetic GitLab analytics DB + 200 questions
python scripts/run_dual_eval.py           # evaluate the agent on both schemas
```

---

## How it works

1. **Schema grounding** — on startup the agent reads the database schema (tables, columns, types) and injects it into the prompt, so it never has to guess names.
2. **Generation** — a natural-language question is sent to an open-source model on Fireworks with the schema context and few-shot guidance.
3. **Execute-then-retry** — the SQL is run immediately. If it errors, the error message is fed back to the model for a single repair pass (this catches most dialect / column mismatches).
4. **Safety layer** (`agent_v2`) — before execution, SQL is validated against an allowlist (SELECT-only), a keyword blocklist (no DDL/DML), injection heuristics, and an enforced row limit. Anything unsafe fails closed with an error rather than running.
5. **Evaluation** — generated results are compared to gold answers with three matchers of increasing leniency, so reported accuracy reflects real capability rather than a single tuned number.

For the full reasoning — model bake-off, design trade-offs, and a fine-tuning
(SFT → DPO → RFT) plan — see [docs/ENGINEERING_WRITEUP.md](docs/ENGINEERING_WRITEUP.md).

---

## What "correct" means here

Text-to-SQL has no single ground truth: many different queries return the same
answer. This project reports **result-based** accuracy at three strictness levels:

- **Strict** — exact columns *and* values match.
- **Column-aware** — same columns, values compared with light normalization.
- **Relaxed** — Spider-style flexible comparison (order/format insensitive).

Reporting all three keeps the numbers honest and shows exactly where the agent
degrades on harder questions.

---

## Dataset

The primary sample database is **Chinook** — a SQLite digital-music-store schema
with 11 tables (`Artist`, `Album`, `Track`, `Customer`, `Invoice`, `InvoiceLine`, …).
A second, synthetic **GitLab analytics** schema (7 tables, 200 templated questions)
is generated locally to test generalization on an unseen schema.

---

## License

Released under the [MIT License](LICENSE).
