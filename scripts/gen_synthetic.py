"""Synthetic question generator for held-out eval.

Why template-based and NOT LLM-generated:
- If we used the same model (kimi-k2p6) to author both the question AND the
  gold SQL, evaluation collapses to self-consistency, not correctness.
- Templates parameterised over the live schema give us deterministic gold
  SQL whose answer is computed by execution. This is the same recipe Spider
  / BIRD use for "easy/medium/hard" tiers.

Coverage tiers (mirrors what an enterprise BI tool sees):
  T1  single-table filter                 (column = value)
  T2  single-table aggregate              (COUNT/SUM/AVG GROUP BY)
  T3  two-table join + filter
  T4  three-table join + aggregate + ORDER BY ... LIMIT
  T5  window function (rank by group)

Run:
  python scripts/gen_synthetic.py
  python -m src.evals --questions data/synthetic_questions.json \
      --out data/synthetic_answers.json --summary-out data/synthetic_metrics.json
"""

from __future__ import annotations

import json
import random
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import load_db  # noqa: E402

DB_PATH = ROOT / "data" / "Chinook.db"
OUT_PATH = ROOT / "data" / "synthetic_questions.json"


# ---------------------------------------------------------------------------
# Template definitions. Each returns (question, gold_sql, tier).
# ---------------------------------------------------------------------------


def t1_filter_customer_country(country: str):
    q = f"List the first name, last name, and email of all customers from {country}."
    s = f"SELECT FirstName, LastName, Email FROM Customer WHERE Country = '{country}';"
    return q, s, "T1"


def t1_filter_track_long(seconds: int):
    ms = seconds * 1000
    q = f"List the names of tracks longer than {seconds} seconds."
    s = f"SELECT Name FROM Track WHERE Milliseconds > {ms};"
    return q, s, "T1"


def t1_filter_invoice_year(year: int):
    q = f"How many invoices were issued in {year}?"
    s = f"SELECT COUNT(*) AS invoice_count FROM Invoice WHERE strftime('%Y', InvoiceDate) = '{year}';"
    return q, s, "T1"


def t2_agg_count_by_country():
    q = "How many customers are there in each country?"
    s = "SELECT Country, COUNT(*) AS customer_count FROM Customer GROUP BY Country ORDER BY customer_count DESC;"
    return q, s, "T2"


def t2_agg_invoice_total_by_year():
    q = "What is the total invoice amount per year?"
    s = "SELECT strftime('%Y', InvoiceDate) AS year, SUM(Total) AS total FROM Invoice GROUP BY year ORDER BY year;"
    return q, s, "T2"


def t2_agg_avg_track_length_by_genre():
    q = "What is the average track length in milliseconds per genre?"
    s = (
        "SELECT g.Name AS genre, AVG(t.Milliseconds) AS avg_ms "
        "FROM Genre g JOIN Track t ON g.GenreId = t.GenreId "
        "GROUP BY g.GenreId, g.Name ORDER BY avg_ms DESC;"
    )
    return q, s, "T2"


def t3_join_artist_album_count():
    q = "How many albums has each artist released? Show artist name and album count, highest first."
    s = (
        "SELECT ar.Name AS artist, COUNT(al.AlbumId) AS album_count "
        "FROM Artist ar LEFT JOIN Album al ON ar.ArtistId = al.ArtistId "
        "GROUP BY ar.ArtistId, ar.Name ORDER BY album_count DESC;"
    )
    return q, s, "T3"


def t3_join_employee_country_customer():
    q = "For each employee, how many customers in the USA do they support?"
    s = (
        "SELECT e.FirstName, e.LastName, COUNT(c.CustomerId) AS us_customer_count "
        "FROM Employee e LEFT JOIN Customer c "
        "  ON e.EmployeeId = c.SupportRepId AND c.Country = 'USA' "
        "GROUP BY e.EmployeeId, e.FirstName, e.LastName ORDER BY us_customer_count DESC;"
    )
    return q, s, "T3"


def t3_join_playlist_genre():
    q = "How many tracks of each genre are in the 'Music' playlist?"
    s = (
        "SELECT g.Name AS genre, COUNT(*) AS track_count "
        "FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId "
        "JOIN Track t ON pt.TrackId = t.TrackId "
        "JOIN Genre g ON t.GenreId = g.GenreId "
        "WHERE p.Name = 'Music' GROUP BY g.GenreId, g.Name ORDER BY track_count DESC;"
    )
    return q, s, "T3"


def t4_top_n_revenue_by_artist(n: int):
    q = f"Who are the top {n} artists by total invoice revenue?"
    s = (
        "SELECT ar.Name AS artist, SUM(il.UnitPrice * il.Quantity) AS revenue "
        "FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId "
        "JOIN Track t ON al.AlbumId = t.AlbumId "
        "JOIN InvoiceLine il ON t.TrackId = il.TrackId "
        f"GROUP BY ar.ArtistId, ar.Name ORDER BY revenue DESC LIMIT {n};"
    )
    return q, s, "T4"


def t4_top_n_customers_lifetime(n: int):
    q = f"Show the top {n} customers by lifetime spending. Include their country."
    s = (
        "SELECT c.FirstName, c.LastName, c.Country, SUM(i.Total) AS lifetime_spend "
        "FROM Customer c JOIN Invoice i ON c.CustomerId = i.CustomerId "
        f"GROUP BY c.CustomerId, c.FirstName, c.LastName, c.Country ORDER BY lifetime_spend DESC LIMIT {n};"
    )
    return q, s, "T4"


def t4_best_selling_track(n: int):
    q = f"What are the {n} best-selling tracks by total quantity sold?"
    s = (
        "SELECT t.Name AS track, SUM(il.Quantity) AS units_sold "
        "FROM Track t JOIN InvoiceLine il ON t.TrackId = il.TrackId "
        f"GROUP BY t.TrackId, t.Name ORDER BY units_sold DESC LIMIT {n};"
    )
    return q, s, "T4"


def t5_window_rank_customer_by_country():
    q = "For each country, rank customers by lifetime spending and return the top spender per country."
    s = (
        "WITH ranked AS ("
        "  SELECT c.Country, c.FirstName, c.LastName, "
        "         COALESCE(SUM(i.Total), 0) AS spend, "
        "         RANK() OVER (PARTITION BY c.Country ORDER BY COALESCE(SUM(i.Total), 0) DESC) AS rk "
        "  FROM Customer c LEFT JOIN Invoice i ON c.CustomerId = i.CustomerId "
        "  GROUP BY c.CustomerId, c.Country, c.FirstName, c.LastName"
        ") SELECT Country, FirstName, LastName, spend FROM ranked WHERE rk = 1 ORDER BY Country;"
    )
    return q, s, "T5"


def t5_window_running_revenue_by_month():
    q = "Show the running cumulative invoice revenue by month."
    s = (
        "SELECT strftime('%Y-%m', InvoiceDate) AS month, "
        "       SUM(Total) AS monthly_total, "
        "       SUM(SUM(Total)) OVER (ORDER BY strftime('%Y-%m', InvoiceDate)) AS cumulative_total "
        "FROM Invoice GROUP BY month ORDER BY month;"
    )
    return q, s, "T5"


TEMPLATES = [
    lambda: t1_filter_customer_country("Germany"),
    lambda: t1_filter_customer_country("Canada"),
    lambda: t1_filter_track_long(400),
    lambda: t1_filter_invoice_year(2022),
    lambda: t2_agg_count_by_country(),
    lambda: t2_agg_invoice_total_by_year(),
    lambda: t2_agg_avg_track_length_by_genre(),
    lambda: t3_join_artist_album_count(),
    lambda: t3_join_employee_country_customer(),
    lambda: t3_join_playlist_genre(),
    lambda: t4_top_n_revenue_by_artist(5),
    lambda: t4_top_n_customers_lifetime(10),
    lambda: t4_best_selling_track(5),
    lambda: t5_window_rank_customer_by_country(),
    lambda: t5_window_running_revenue_by_month(),
]


def execute_gold(conn: sqlite3.Connection, sql: str) -> List[Dict[str, Any]]:
    cur = conn.execute(sql)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def main() -> int:
    random.seed(0)
    if not DB_PATH.exists():
        print(f"ERROR: {DB_PATH} not found. Run `python scripts/setup_db.py` first.")
        return 1
    conn = load_db(str(DB_PATH))

    questions: List[Dict[str, Any]] = []
    skipped = 0
    for i, gen in enumerate(TEMPLATES, start=1):
        q, sql, tier = gen()
        try:
            expected = execute_gold(conn, sql)
        except sqlite3.Error as e:
            print(f"  SKIP s_{i:03d} ({tier}): gold SQL failed: {e}")
            skipped += 1
            continue
        questions.append(
            {
                "id": f"s_{i:03d}",
                "tier": tier,
                "question": q,
                "gold_sql": sql,
                "expected_result": expected,
            }
        )
        print(f"  OK   s_{i:03d} ({tier}, {len(expected)} rows): {q[:70]}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps(questions, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(f"\nWrote {len(questions)} questions to {OUT_PATH}  (skipped {skipped})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
