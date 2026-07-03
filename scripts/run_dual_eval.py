"""Eval harness to run against both Chinook and GitLab schemas, reporting all three matchers."""
import sqlite3
import json
from pathlib import Path
from typing import Any, Dict, List
import sys

# Add the repo root to the path so `src` is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agent import TextToSQLAgent as BaseAgent
from src.evals_v2 import EvalResult, result_match_strict, result_match_column_aware, result_match_relaxed


def run_eval_on_schema(db_path: str, questions_path: str, schema_name: str, sample_size: int = None) -> Dict[str, Any]:
    """Run evaluation on a schema."""
    print(f"\n{'='*80}")
    print(f"EVAL: {schema_name}")
    print(f"{'='*80}")
    
    # Load questions
    questions = json.loads(Path(questions_path).read_text(encoding='utf-8'))
    if sample_size:
        questions = questions[:sample_size]
    
    # Connect to DB and create agent
    conn = sqlite3.connect(db_path)
    agent = BaseAgent(conn=conn)
    
    results = []
    for q in questions:
        qid = q["id"]
        question = q["question"]
        gold_sql = q.get("gold_sql")
        expected_result = q.get("expected_result")
        
        # Run agent
        result = agent.ask(question)
        
        # Evaluate
        eval_res = EvalResult(qid, question, gold_sql, result.sql, result.rows, result.error)
        strict, col_aware, relaxed = eval_res.match(expected_result) if expected_result else (None, None, None)
        
        results.append({
            "id": qid,
            "question": question,
            "sql": result.sql,
            "executed": result.ok,
            "error": result.error,
            "match_strict": strict,
            "match_column_aware": col_aware,
            "match_relaxed": relaxed,
            "latency_s": result.latency_s,
        })
        
        flag = "✓" if result.ok else "✗"
        m_strict = "✓" if strict else ("✗" if strict is False else "-")
        m_col = "✓" if col_aware else ("✗" if col_aware is False else "-")
        m_relax = "✓" if relaxed else ("✗" if relaxed is False else "-")
        print(f"{flag} {qid:6} | strict={m_strict} col_aware={m_col} relaxed={m_relax} | {question[:60]}")
    
    # Summary
    exec_ok = sum(1 for r in results if r["executed"])
    strict_ok = sum(1 for r in results if r["match_strict"] is True)
    col_ok = sum(1 for r in results if r["match_column_aware"] is True)
    relax_ok = sum(1 for r in results if r["match_relaxed"] is True)
    n = len(results)
    
    print(f"\n{'─'*80}")
    print(f"Summary ({n} questions):")
    print(f"  Execution accuracy     : {exec_ok}/{n} ({100*exec_ok/n:.1f}%)")
    print(f"  Strict match           : {strict_ok}/{n} ({100*strict_ok/n:.1f}%)")
    print(f"  Column-aware match     : {col_ok}/{n} ({100*col_ok/n:.1f}%)")
    print(f"  Relaxed match          : {relax_ok}/{n} ({100*relax_ok/n:.1f}%)")
    print(f"{'─'*80}\n")
    
    return {
        "schema": schema_name,
        "num_questions": n,
        "execution_accuracy": exec_ok / n,
        "match_strict": strict_ok / n,
        "match_column_aware": col_ok / n,
        "match_relaxed": relax_ok / n,
        "per_question": results,
    }


if __name__ == '__main__':
    # Eval on Chinook (base agent)
    chinook_result = run_eval_on_schema(
        "data/Chinook.db",
        "data/dev_questions_with_answers.json",
        "Chinook (base agent)",
        sample_size=10
    )
    
    # Eval on GitLab (second schema) - generate DB first if needed
    gitlab_db = Path("data/GitLabAnalytics.db")
    if not gitlab_db.exists():
        print("Generating GitLab DB...")
        import subprocess
        subprocess.run([sys.executable, "scripts/gen_gitlab_standalone.py"], check=True)
    
    gitlab_result = run_eval_on_schema(
        str(gitlab_db),
        "data/gitlab_questions.json",
        "GitLab Analytics (second schema)",
        sample_size=20
    )
    
    # Write results
    output = {
        "chinook": chinook_result,
        "gitlab": gitlab_result,
    }
    
    output_path = Path("data/eval_results_v2.json")
    output_path.write_text(json.dumps(output, indent=2, default=str), encoding='utf-8')
    print(f"\n✓ Results written to {output_path}")
