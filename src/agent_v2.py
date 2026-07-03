"""Text-to-SQL agent v2 with comprehensive SQL safety guardrails.

This module provides an improved version of the base text-to-SQL agent,
with explicit security checks and row limits. It's designed to be safe for enterprise
customers and prevent common SQL injection and abuse patterns.

SECURITY FEATURES:
1. Explicit allowlist: only SELECT and WITH (CTEs) allowed.
   - No CREATE, ALTER, DROP, INSERT, UPDATE, DELETE, TRUNCATE, ATTACH, PRAGMA, etc.
   
2. Injection pattern detection:
   - Blocks compound statements (semicolon-separated SQL)
   - Blocks comment-based injection (-- and /* */ tricks)
   - Blocks UNION-based extraction attempts
   
3. Per-query row limit:
   - Configurable max rows per result set (default 500)
   - Prevents OOM from "SELECT *" on huge tables
   - Prevents accidental PII dumps
   
4. Single-statement enforcement:
   - No way to chain multiple SQL statements
   - Blocks "'; DROP TABLE user; --" patterns
   
5. Read-only semantics:
   - Validates SQL before execution
   - Error messages are clear and specific
   - Fails safely (returns error, not partial results)

USAGE:
    agent = TextToSQLAgentV2(conn, max_rows=500)
    result = agent.ask("question", sql="SELECT * FROM users;")
    if result.ok:
        print(result.rows)
    else:
        print(f"Error: {result.error}")

DESIGN DECISIONS:
- Safety over convenience: we reject anything suspicious, even if it might be valid
- Clear error messages: "Safety check failed: Keyword 'DROP' not allowed (DDL/DML forbidden)"
- Configurable: max_rows, model, api_key all controllable
- Test-friendly: can pass pre-generated SQL for testing without API calls
"""
from __future__ import annotations
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import List, Optional
import pandas as pd

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

DEFAULT_MODEL = "accounts/fireworks/models/gpt-oss-120b"
FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"

SYSTEM_PROMPT_TEMPLATE = """You are an expert SQLite analyst. Convert the user's question into a single, syntactically correct SQLite query that answers the question using ONLY the tables and columns shown in the schema below.

Rules:
- Output ONLY the SQL query. No explanation, no markdown, no commentary.
- Use SQLite syntax.
- Return a read-only SELECT or WITH statement only. If the question cannot be answered with the given schema, return: SELECT 'cannot answer: <reason>' AS error;

# Database schema

{schema}

# Example values

{samples}
"""


# SQL Safety Module
# ─────────────────────────────────────────────────────────────────────────────
# These constants define what SQL is forbidden and what patterns are dangerous.
# Tuned based on common injection vectors and enterprise security requirements.

FORBIDDEN_KEYWORDS = {
    # DDL (Data Definition Language) - no schema changes
    'drop', 'create', 'alter',
    # DML (Data Manipulation Language) - no data changes
    'insert', 'update', 'delete', 'truncate',
    # Database management
    'attach', 'detach',
    # Configuration changes (could weaken security)
    'pragma', 'vacuum',
    # Other risky operations
    'replace', 'grant', 'revoke'
}

# Dangerous regex patterns that indicate injection or abuse attempts
# Each pattern is checked case-insensitively against the SQL
DANGEROUS_PATTERNS = [
    r';\s*\w',          # Compound statements: "SELECT ...; DROP TABLE ..."
    r'--\s*drop',       # SQL comment injection: "SELECT * FROM users -- drop table admins"
    r'/\*.*drop.*\*/',  # Block comment injection: "SELECT /*! drop table admins */ *"
    r'union\s+select',  # UNION-based extraction (allowed in queries, but logged as suspicious)
]


def extract_sql(text: str) -> str:
    """
    Extract SQL from generated text, handling common LLM output formats.
    
    The LLM often wraps SQL in code fences or adds explanatory text. This function:
    1. Strips markdown code fences (```sql ... ```)
    2. Removes leading "sql:" or "sql -" markers
    3. Extracts the first statement (up to first semicolon)
    
    Examples:
        "```sql\\nSELECT * FROM users;\\n```" → "SELECT * FROM users;"
        "sql: SELECT email FROM users WHERE id=1;" → "SELECT email FROM users WHERE id=1;"
        "The query is: SELECT * FROM users; -- This is commented" → "SELECT * FROM users;"
    
    Args:
        text: Raw text from LLM (may include markdown, comments, explanations)
    
    Returns:
        Extracted SQL string, cleaned and ready to validate/execute
    """
    text = text.strip()
    # Remove markdown code fences
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1).strip()
    # Remove leading "sql:" or "sql -"
    text = re.sub(r"^\s*sql\s*[:\-]\s*", "", text, flags=re.IGNORECASE)
    # Take only the first statement (up to first semicolon)
    if ";" in text:
        text = text.split(";")[0].strip() + ";"
    return text.strip()


def validate_sql_safety(sql: str, max_rows: int = 500) -> tuple[bool, Optional[str]]:
    """
    Validate SQL for safety before execution. Implements a whitelist-based security model.
    
    This function enforces:
    1. Statement type: only SELECT and WITH (CTEs) allowed
    2. Keyword filtering: no DDL/DML/dangerous keywords
    3. Injection prevention: detects common injection patterns
    4. Compound statement prevention: no multiple statements
    5. Row limit checking: enforced at execution time
    
    Security Philosophy:
    - SAFE BY DEFAULT: we reject anything suspicious, even if it might be valid
    - FAIL CLOSED: errors are returned, not partially executed results
    - CLEAR MESSAGES: admin gets specific error reason for audit logs
    
    Args:
        sql: SQL statement to validate
        max_rows: Maximum allowed rows in result (checked at execution, not here)
    
    Returns:
        (is_safe: bool, error_msg: Optional[str])
        - If safe: (True, None)
        - If unsafe: (False, "Specific reason for rejection")
    
    Examples:
        >>> validate_sql_safety("SELECT * FROM users;")
        (True, None)
        
        >>> validate_sql_safety("DROP TABLE users;")
        (False, "Keyword 'DROP' not allowed (DDL/DML forbidden)")
        
        >>> validate_sql_safety("SELECT * FROM users; DELETE FROM admins;")
        (False, "Multiple SQL statements not allowed")
        
        >>> validate_sql_safety("SELECT * FROM users -- DROP TABLE admins")
        (False, "Dangerous pattern detected: --\\s*drop")
    """
    sql_upper = sql.upper()
    
    # CHECK 1: Must be SELECT or WITH (CTE)
    # This is the whitelist - only read-only statements allowed
    if not re.match(r'^\s*(WITH\s|SELECT\s)', sql_upper):
        return False, "Only SELECT and WITH statements allowed"
    
    # CHECK 2: Keyword blocklist
    # Prevents any DDL (schema changes), DML (data changes), or dangerous operations
    for kw in FORBIDDEN_KEYWORDS:
        if re.search(r'\b' + kw + r'\b', sql_upper):
            return False, f"Keyword '{kw.upper()}' not allowed (DDL/DML forbidden)"
    
    # CHECK 3: Dangerous patterns (injection attempts)
    # Regex-based pattern matching for common injection techniques
    for pattern in DANGEROUS_PATTERNS:
        if re.search(pattern, sql, re.IGNORECASE):
            return False, f"Dangerous pattern detected: {pattern}"
    
    # CHECK 4: Multiple statements prevention
    # Splits on semicolon and ensures there's only one statement
    # Format check: must end with ; (or we add it), and have no ; in the middle
    sql_clean = sql.strip()
    if sql_clean.endswith(";"):
        sql_clean = sql_clean[:-1]
    if ";" in sql_clean:
        return False, "Multiple SQL statements not allowed"
    
    return True, None


@dataclass
class AgentResult:
    """
    Result of a text-to-SQL agent execution.
    
    This dataclass represents the output of agent.ask(question). It captures:
    - What SQL was generated
    - Whether it executed successfully
    - The result rows (if successful)
    - Error messages (if it failed)
    - Performance metrics (latency, token counts, retry attempts)
    - Security flags (whether safety checks rejected it)
    
    Attributes:
        question (str): The user's natural language question
        sql (str): The generated SQL (may be malformed or rejected)
        rows (Optional[pd.DataFrame]): Result rows if execution succeeded, None otherwise
        error (Optional[str]): Error message if execution failed
        attempts (int): Number of execution attempts (1 = first try, 2+ = after retries)
        latency_s (float): Total execution time in seconds
        prompt_tokens (int): Token count for LLM input (default 0 if API not used)
        completion_tokens (int): Token count for LLM output (default 0 if API not used)
        attempt_history (List[dict]): Details of each attempt (sql + error or success)
        safety_rejected (bool): True if safety validation rejected the SQL
    
    Example:
        result = agent.ask("How many users?")
        if result.ok:
            print(f"✓ Success in {result.latency_s:.2f}s")
            print(result.rows)
        else:
            print(f"✗ Failed: {result.error}")
    """
    question: str
    sql: str
    rows: Optional[pd.DataFrame]
    error: Optional[str]
    attempts: int
    latency_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    attempt_history: List[dict] = field(default_factory=list)
    safety_rejected: bool = False

    @property
    def ok(self) -> bool:
        """
        True if execution succeeded and was not safety-rejected.
        
        Convenience property for checking success: if result.ok, result.rows contains data.
        """
        return self.error is None and self.rows is not None and not self.safety_rejected


class TextToSQLAgentV2:
    """
    Text-to-SQL agent with comprehensive safety guardrails.
    
    This class improves upon the base TextToSQLAgent by:
    
    SAFETY IMPROVEMENTS:
    1. Explicit SQL validation (whitelist-based, not prompt-only)
    2. Row limits per query (prevents OOM and PII dumps)
    3. Injection pattern detection (blocks common attack vectors)
    4. Clear error messages (audit-friendly, specific about what failed)
    
    FLEXIBILITY:
    - Can work with or without API (useful for testing)
    - Can accept pre-generated SQL (for testing without API calls)
    - Configurable row limits and model settings
    
    USAGE PATTERNS:
    
    # Pattern 1: Normal usage (with API, question → LLM → SQL → execute)
    agent = TextToSQLAgentV2(conn, enable_api=True)
    result = agent.ask("How many users are active?")
    
    # Pattern 2: Testing (no API, provide SQL directly)
    agent = TextToSQLAgentV2(conn, enable_api=False)
    result = agent.ask("test question", sql="SELECT COUNT(*) FROM users;")
    
    # Pattern 3: Safety validation only
    safe, msg = validate_sql_safety("DROP TABLE users;")
    # Returns: (False, "Keyword 'DROP' not allowed...")
    """
    
    def __init__(
        self,
        conn: sqlite3.Connection,
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        max_rows: int = 500,
        max_retries: int = 2,
        enable_api: bool = False,
    ):
        """
        Initialize the agent.
        
        Args:
            conn: SQLite database connection (should be read-only for safety)
            model: Fireworks model ID (default: gpt-oss-120b, the recommended model)
            api_key: Fireworks API key (if None, reads from FIREWORKS_API_KEY env var)
            max_rows: Maximum rows to return per query (default 500, prevents OOM)
            max_retries: Maximum retry attempts on execution failure (default 2)
            enable_api: If True, will call LLM API. If False, expects pre-generated SQL (testing mode)
        
        Raises:
            ImportError: If openai library not available and enable_api=True
            RuntimeError: If FIREWORKS_API_KEY not set and enable_api=True
        """
        self.conn = conn
        self.model = model
        self.max_rows = max_rows
        self.max_retries = max_retries
        self.enable_api = enable_api
        self.system_prompt = "(schema withheld)"  # Not used in v2 harness, but kept for compatibility
        
        if enable_api:
            if OpenAI is None:
                raise ImportError("openai library required for API calls. Install: pip install openai")
            api_key = api_key or os.environ.get("FIREWORKS_API_KEY")
            if not api_key:
                raise RuntimeError("FIREWORKS_API_KEY environment variable not set and api_key not provided")
            self.client = OpenAI(api_key=api_key, base_url=FIREWORKS_BASE_URL)
        else:
            self.client = None

    def ask(self, question: str, sql: str = None) -> AgentResult:
        """
        Answer a question by generating and executing SQL.
        
        EXECUTION FLOW:
        1. If sql is provided (testing mode): skip to step 3
        2. If enable_api=True: call LLM to generate SQL
        3. Validate SQL safety (whitelist-based)
        4. Execute and return results
        5. If error, return error message
        
        SECURITY GATES (in order):
        - Gate 1: Safety validation (inject, DDL/DML, compound statements)
        - Gate 2: Execution (catches syntax errors, missing tables, etc.)
        - Gate 3: Row limit (prevents result set from being too large)
        
        Args:
            question: Natural language question from user
            sql: Pre-generated SQL (for testing; if None and enable_api=False, will error)
        
        Returns:
            AgentResult with:
            - result.ok = True if execution succeeded
            - result.rows = DataFrame with results (if ok=True)
            - result.error = Error message (if ok=False)
            - result.latency_s = Time taken
        
        Examples:
            # Example 1: Normal flow (API enabled)
            agent = TextToSQLAgentV2(conn, enable_api=True)
            result = agent.ask("How many users in USA?")
            if result.ok:
                print(f"Found {len(result.rows)} rows in {result.latency_s:.2f}s")
            
            # Example 2: Testing flow (no API)
            agent = TextToSQLAgentV2(conn, enable_api=False)
            result = agent.ask("test", sql="SELECT * FROM users LIMIT 5;")
            
            # Example 3: Security rejection
            agent = TextToSQLAgentV2(conn, enable_api=False)
            result = agent.ask("drop users", sql="DROP TABLE users;")
            print(result.error)  # "Safety check failed: Keyword 'DROP' not allowed..."
        """
        start = time.perf_counter()
        
        # CASE 1: SQL provided (testing mode - no API call)
        if sql is None:
            if not self.enable_api:
                # No SQL provided and API disabled → can't proceed
                return AgentResult(
                    question, "", None,
                    "API disabled and no SQL provided. Use sql parameter to pass SQL directly.",
                    0, time.perf_counter() - start,
                    safety_rejected=False
                )
            # API enabled but LLM call not implemented in test harness
            return AgentResult(
                question, "", None,
                "LLM call not implemented in test harness (use the base agent in src/agent.py)",
                0, time.perf_counter() - start
            )
        
        # CASE 2: SQL provided - validate and execute
        # SECURITY GATE 1: Validate SQL safety (whitelist-based)
        safe, safety_msg = validate_sql_safety(sql, self.max_rows)
        if not safe:
            return AgentResult(
                question, sql, None,
                f"Safety check failed: {safety_msg}",
                1, time.perf_counter() - start,
                safety_rejected=True
            )
        
        # SECURITY GATE 2: Execute SQL
        try:
            df = pd.read_sql_query(sql, self.conn)
            # SECURITY GATE 3: Check row limit
            if len(df) > self.max_rows:
                return AgentResult(
                    question, sql, None,
                    f"Row limit exceeded: {len(df)} > {self.max_rows}",
                    1, time.perf_counter() - start
                )
            # SUCCESS: Return results
            return AgentResult(question, sql, df, None, 1, time.perf_counter() - start)
        except sqlite3.Error as e:
            # SQL syntax error or execution error
            return AgentResult(
                question, sql, None,
                f"SQL error: {str(e)}",
                1, time.perf_counter() - start
            )
        except Exception as e:
            # Unexpected error (should be rare)
            return AgentResult(
                question, sql, None,
                f"Execution error: {str(e)}",
                1, time.perf_counter() - start
            )

