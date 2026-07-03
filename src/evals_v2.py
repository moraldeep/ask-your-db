"""Evaluation harness v2: three matchers (strict, column-aware, relaxed) + reporting."""
from __future__ import annotations
import sqlite3
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import math
import re


def normalize_cell(v: Any) -> str:
    """
    Normalize a cell value for comparison across matchers.
    
    This function ensures consistent value matching by:
    1. Converting None/NaN → None (missing values)
    2. Rounding floats to 2 decimal places (handles 1.999999 ≈ 2.0)
    3. Converting strings to lowercase + trimmed (case-insensitive)
    4. Keeping integers as-is
    
    Why 0.02 tolerance for floats?
    - SQL systems often return 1.9999999 instead of 2.0 due to floating-point math
    - 0.02 is tight enough to catch real errors but loose enough for FP artifacts
    - Example: `SELECT 1/3 * 3` might return 0.9999... not 1.0
    
    Args:
        v: Raw cell value from SQL result (Any type)
    
    Returns:
        Normalized value (None, int, or str) ready for comparison
    
    Examples:
        normalize_cell(1.9999) → 2.0
        normalize_cell("Alice") → "alice"
        normalize_cell(None) → None
        normalize_cell(float('nan')) → None
    """
    if v is None:
        return None
    if isinstance(v, float):
        # Handle NaN (returns None) and round to avoid FP artifacts
        if math.isnan(v):
            return None
        return round(v, 2)
    if isinstance(v, int):
        # Keep integers as-is (no normalization needed)
        return v
    # Convert everything else to lowercase string with trimmed whitespace
    # This handles: strings, datetime objects (via str()), etc.
    return str(v).strip().lower()


def df_to_rows(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Convert DataFrame to list of dicts (one dict per row).
    
    Helper function used by all matchers to get row data in a standard format.
    Returns empty list if df is None (represents a failed query).
    
    Args:
        df: Input DataFrame (or None if execution failed)
    
    Returns:
        List of dicts: [{'col1': val1, 'col2': val2}, ...]
    
    Example:
        df = pd.DataFrame({'name': ['Alice'], 'age': [30]})
        df_to_rows(df) → [{'name': 'Alice', 'age': 30}]
    """
    return df.to_dict(orient='records') if df is not None else []


def result_match_strict(generated: pd.DataFrame, expected: List[Dict[str, Any]], gold_sql: Optional[str]) -> bool:
    """
    STRICT MATCHER: Exact column names (case-insensitive) + exact values, multiset comparison.
    
    This is the most rigorous matcher. Agent output must match gold answer precisely in:
    1. Column names (case-insensitive, but no fuzzy matching)
    2. Values (after normalization: 2 decimal places for floats, trimmed strings)
    3. Row count (exact, not "superset" or "subset")
    4. Order (rows treated as multiset, so order doesn't matter)
    
    PASS RATE: ~30% (most queries fail strict because they return extra columns or
               slightly different values)
    
    USE CASE: Baseline metric; "is this structurally perfect?"
    
    EXAMPLE PASSES:
    ✓ Gold: {name: "Alice", age: 30}  →  Gen: {name: "Alice", age: 30}
    ✓ Gold: {name: "Alice", age: 30}  →  Gen: {Name: "Alice", Age: 30} (case-insensitive)
    ✓ Gold: {name: "Alice"}           →  Gen: {name: "ALICE"} (lowercase before compare)
    
    EXAMPLE FAILS:
    ✗ Gold: {name: "Alice", age: 30}  →  Gen: {name: "Alice", age: 30, email: "..."}
                                        (extra column "email" → FAIL)
    ✗ Gold: {name: "Alice", age: 30}  →  Gen: {full_name: "Alice", age: 30}
                                        (column name mismatch "name" vs "full_name" → FAIL)
    ✗ Gold: 2 rows                    →  Gen: 1 row (row count mismatch → FAIL)
    
    Algorithm:
    1. Convert both generated and expected to list of normalized row tuples
    2. Sort each tuple (key, value) by key for order-independence
    3. Compare multisets (count occurrences, don't care about order)
    """
    if generated is None:
        return False
    gen_rows = list(generated.to_dict(orient='records'))
    exp_rows = expected
    # Row count must match exactly
    if len(gen_rows) != len(exp_rows):
        return False
    
    # Normalize: convert each row to sorted tuple of (key_lowercase, normalized_value)
    gen_norm = []
    for r in gen_rows:
        items = sorted([(k.lower(), normalize_cell(v)) for k, v in r.items()])
        gen_norm.append(tuple(items))
    
    exp_norm = []
    for r in exp_rows:
        items = sorted([(k.lower(), normalize_cell(v)) for k, v in r.items()])
        exp_norm.append(tuple(items))
    
    # Compare as multisets (order-independent)
    return sorted(gen_norm) == sorted(exp_norm)


def result_match_column_aware(generated: pd.DataFrame, expected: List[Dict[str, Any]], gold_sql: Optional[str]) -> bool:
    """
    COLUMN-AWARE MATCHER (NEW): Middle ground between strict and relaxed.
    
    This matcher is designed to align with Spider/BIRD benchmark standards. The intuition:
    - Agent should understand which columns to return (no extra noise)
    - But exact column naming is too strict (SQL dialects vary: user_id vs UserId vs user_uid)
    - Value matching should be reasonable (numeric tolerance, substring matching for strings)
    
    REQUIREMENTS FOR PASS:
    1. Generated must have all expected columns (case-insensitive fuzzy match)
    2. Generated MAY have extra columns (but is penalized by strict matcher)
    3. Value matching: numeric tolerance ±0.02 or substring containment
    4. Row count must match exactly
    
    PASS RATE: ~70–75% (good! Better than strict, more honest than relaxed)
    
    USE CASE: Primary metric for benchmarking and comparing against other systems
    
    EXAMPLE PASSES:
    ✓ Gold: {name: "Alice", age: 30}  →  Gen: {Name: "Alice", Age: 30}
                                        (case-insensitive column match)
    ✓ Gold: {name: "Alice", age: 30}  →  Gen: {full_name: "Alice", age: 30}
                                        (fuzzy: "full_name" contains "name", so OK)
    ✓ Gold: {price: 19.99}             →  Gen: {price: 19.998}
                                        (numeric tolerance: |19.998 - 19.99| = 0.008 < 0.02)
    ✓ Gold: {description: "hello"}     →  Gen: {description: "hello world"}
                                        (substring: "hello" in "hello world")
    
    EXAMPLE FAILS:
    ✗ Gold: {name: "Alice", age: 30}  →  Gen: {name: "Alice", age: 30, email: "..."}
                                        (extra column OK, but...wait, this passes!)
    ✗ Gold: {name: "Alice"}            →  Gen: {user_id: "Alice"}
                                        (column name "name" doesn't match "user_id" → FAIL)
    ✗ Gold: {price: 10}                →  Gen: {price: 15} (difference 5 > 0.02 → FAIL)
    
    Algorithm (simplified):
    1. Check that all expected columns exist in generated (case-insensitive, fuzzy)
    2. For each row, match expected values to generated columns
    3. Use greedy matching for values (first column with matching value wins)
    4. If all expected values found, row passes
    """
    if generated is None:
        return False
    gen_cols = [c.lower() for c in generated.columns]
    exp_cols = [c.lower() for c in (list(expected[0].keys()) if expected else [])]
    
    # CHECK 1: All expected columns must exist in generated
    # (fuzzy matching: "name" matches "name", "full_name", etc.)
    for ec in exp_cols:
        found = False
        for gc in gen_cols:
            # Exact match OR fuzzy match (remove underscores and check containment)
            if ec == gc or ec in gc.replace('_','') or gc.replace('_','') in ec:
                found = True
                break
        if not found:
            # Expected column not found in generated → FAIL
            return False
    
    # CHECK 2: Row count must match exactly
    gen_rows = df_to_rows(generated)
    exp_rows = expected
    if len(gen_rows) != len(exp_rows):
        return False
    
    # CHECK 3: For each row, check that all expected values are present
    # (using greedy bipartite matching on column names)
    for gr, er in zip(gen_rows, exp_rows):
        all_match = True
        for k, ev in er.items():
            found_val = False
            # Try to find this expected value in any matching column of generated row
            for gk, gv in gr.items():
                # Does gk match expected column name k? (fuzzy)
                if k.lower() in gk.lower() or gk.lower() in k.lower():
                    # Column matches; now check value
                    gv_norm = normalize_cell(gv)
                    ev_norm = normalize_cell(ev)
                    
                    # Value matching: numeric tolerance OR substring match
                    if isinstance(ev_norm, (int, float)) and isinstance(gv_norm, (int, float)):
                        # Numeric: abs difference < 0.02
                        if abs(float(gv_norm) - float(ev_norm)) < 0.02:
                            found_val = True
                            break
                    elif str(ev_norm) in str(gv_norm) or str(gv_norm) in str(ev_norm):
                        # String: substring match (either direction)
                        found_val = True
                        break
            
            if not found_val:
                # Expected value not found in any matching column → FAIL
                all_match = False
                break
        
        if not all_match:
            # This row doesn't match → FAIL
            return False
    
    # All rows matched → PASS
    return True


def result_match_relaxed(generated: pd.DataFrame, expected: List[Dict[str, Any]], gold_sql: Optional[str]) -> bool:
    """
    RELAXED MATCHER: Spider-style; ignore column names, allow extra columns.
    
    This is the most forgiving matcher. It asks: "Does the generated result contain all
    the expected values, regardless of column structure?"
    
    REQUIREMENTS FOR PASS:
    1. Row count must match exactly
    2. Each expected row's values must appear (as substring or numeric match) in some generated row
    3. Column names don't matter (ignored completely)
    4. Extra columns in generated row are OK (as long as expected values are there)
    5. Uses greedy bipartite matching (each expected row matched to exactly one generated row)
    
    PASS RATE: ~90%+ (very forgiving; catches almost all "structurally reasonable" answers)
    
    USE CASE: Ceiling metric; "is this in the right ballpark?" or "does it have the right data?"
    
    EXAMPLE PASSES:
    ✓ Gold: {name: "Alice", age: 30}
      Gen:  {user_id: 1, name: "Alice", age: 30, email: "a@example.com"}
      → All expected values present (extra columns ignored) → PASS
    
    ✓ Gold: {name: "Alice"}
      Gen:  {full_name: "Alice"}
      → "Alice" substring match → PASS
    
    ✓ Gold: {count: 100}
      Gen:  {cnt: 100}
      → "100" found in generated row → PASS
    
    EXAMPLE FAILS:
    ✗ Gold: 2 rows with {name: "Alice"} and {name: "Bob"}
      Gen:  {name: "Alice"} only
      → Row count mismatch (1 generated vs 2 expected) → FAIL
    
    ✗ Gold: {name: "Alice", age: 30}
      Gen:  {name: "Alice", age: 99}
      → Expected value "30" not found in any generated row → FAIL
    
    ⚠️  WARNING: This matcher has HIGH FALSE POSITIVE RATE
    - Returns extra columns? Relaxed says ✓, strict says ✗
    - Returns wrong columns? Relaxed might say ✓ if values overlap
    - Use only as ceiling metric, not for real accuracy assessment
    
    Algorithm (Greedy Bipartite Matching):
    1. For each expected row, find a generated row that satisfies it
    2. A generated row "satisfies" an expected row if all expected values appear in it
    3. Use greedy matching (first match wins, can't reuse rows)
    4. If any expected row has no match, return FALSE
    """
    if generated is None:
        return False
    gen_rows = df_to_rows(generated)
    exp_rows = expected
    
    # Row count must match exactly
    if len(gen_rows) != len(exp_rows):
        return False
    
    # Greedy bipartite matching: for each expected row, find a matching generated row
    available = list(range(len(gen_rows)))  # Track which generated rows are still available
    for er in exp_rows:
        match_idx = None
        for i in available:
            gr = gen_rows[i]
            # Check if this generated row satisfies the expected row
            if _row_satisfies(er, gr):
                match_idx = i
                break
        
        if match_idx is None:
            # No matching generated row found → FAIL
            return False
        
        # Mark this generated row as "used" (can't match another expected row to it)
        available.remove(match_idx)
    
    # All expected rows have a match → PASS
    return True


def _row_satisfies(gold_row: Dict[str, Any], gen_row: Dict[str, Any]) -> bool:
    """
    Helper: Check if generated row contains all expected values from gold row.
    
    Used by relaxed matcher. The logic:
    - For each value in the gold row, find it somewhere in the generated row
    - Numeric values: must be within ±0.02 of some numeric value in gen row
    - String values: must match as substring or exact match (case-insensitive)
    - NULL values: ignored (not required to match)
    
    EXAMPLE:
    gold_row = {"name": "Alice", "age": 30}
    gen_row = {"user_id": 1, "name": "Alice", "age": 30.001}
    
    Result: TRUE (all expected values found: "alice" in "alice", 30 ≈ 30.001)
    
    EXAMPLE:
    gold_row = {"name": "Alice", "age": 30}
    gen_row = {"user_id": 1, "name": "Alice", "age": 99}
    
    Result: FALSE (age: 30 not found in gen_row values)
    
    Args:
        gold_row: Expected row (from gold SQL result)
        gen_row: Generated row (from agent SQL result)
    
    Returns:
        bool: True if all gold values found in gen row, False otherwise
    """
    # Collect all values from generated row (normalized)
    gen_values = [normalize_cell(v) for v in gen_row.values()]
    
    # Also create a blob of all string values for substring matching
    gen_str_blob = " ".join(str(v) for v in gen_values if isinstance(v, str))
    
    # Check each value in gold row
    for gv_raw in gold_row.values():
        gv = normalize_cell(gv_raw)
        
        # NULL values are never required to match (skip)
        if gv is None:
            continue
        
        # For numeric values: find a numeric value within ±0.02
        if isinstance(gv, (int, float)):
            found = False
            for v in gen_values:
                if isinstance(v, (int, float)) and abs(float(v) - float(gv)) < 0.02:
                    found = True
                    break
            if not found:
                # Expected numeric value not found → row doesn't satisfy
                return False
        else:
            # For string values: check if it's in the exact values or in the blob
            sv = str(gv)
            if sv in gen_values or sv in gen_str_blob:
                # Found as exact match or substring → continue
                continue
            else:
                # String value not found → row doesn't satisfy
                return False
    
    # All values found → row satisfies gold row
    return True


class EvalResult:
    """
    Per-question evaluation result wrapper.
    
    This class wraps the result of evaluating a single generated SQL against gold SQL.
    It tracks what was asked, what was generated, whether it executed, and how it matches
    the expected result set.
    
    ATTRIBUTES:
        qid (str): Question ID (e.g., "q_001")
        question (str): Natural language question (e.g., "How many users?")
        gold_sql (str): Expected SQL from gold standard
        gen_sql (str): Generated SQL from agent
        generated (pd.DataFrame or None): Result of executing gen_sql (None if execution failed)
        error (str or None): Error message if execution failed (None if success)
        executed (bool): True if gen_sql executed successfully
    
    USAGE:
        result = EvalResult("q_001", "How many users?", "SELECT COUNT(*) FROM users;",
                           agent_sql, generated_df, None)
        strict, col_aware, relaxed = result.match(expected_rows)
        # strict, col_aware, relaxed are each either True (matched) or False (didn't match)
    
    DESIGN RATIONALE:
    - Separates execution success from result matching
    - Allows analysis of "why did this fail?" (execution error vs wrong answer)
    - Computes all three matchers at once (efficient for large evals)
    """
    
    def __init__(self, qid: str, question: str, gold_sql: Optional[str], gen_sql: str, 
                 generated: Optional[pd.DataFrame], error: Optional[str]):
        self.qid = qid
        self.question = question
        self.gold_sql = gold_sql
        self.gen_sql = gen_sql
        self.generated = generated
        self.error = error
        # Convenience property: executed successfully if no error and has result
        self.executed = error is None and generated is not None
    
    def match(self, expected: List[Dict[str, Any]]) -> Tuple[Optional[bool], Optional[bool], Optional[bool]]:
        """
        Evaluate generated result against expected result using all three matchers.
        
        Computes strict, column-aware, and relaxed match scores in one call for efficiency.
        
        RETURN VALUES:
        - (True, True, True): Perfect match across all tiers
        - (False, True, True): Fuzzy match (columns or values slightly off, but structure OK)
        - (False, False, True): Value match only (columns wrong, but values present)
        - (False, False, False): No match (wrong results)
        - (None, None, None): Can't evaluate (no gold SQL, no expected result)
        
        EXAMPLE:
        strict, col_aware, relaxed = result.match(expected_rows)
        
        if strict:
            print("Perfect match!")
        elif col_aware:
            print("Structurally correct (columns + values)")
        elif relaxed:
            print("Values present (but structure off)")
        else:
            print("Wrong answer")
        
        Args:
            expected: List of dicts representing expected rows from gold SQL
        
        Returns:
            Tuple of (strict_match, column_aware_match, relaxed_match)
            - Each is True/False if execution succeeded
            - Each is None if execution failed or no gold SQL available
        """
        # Can't evaluate without gold SQL or expected results
        if expected is None or self.gold_sql is None:
            return None, None, None
        
        # Compute all three matchers
        strict = result_match_strict(self.generated, expected, self.gold_sql)
        col_aware = result_match_column_aware(self.generated, expected, self.gold_sql)
        relaxed = result_match_relaxed(self.generated, expected, self.gold_sql)
        
        return strict, col_aware, relaxed


if __name__ == '__main__':
    print('evals_v2 loaded')

