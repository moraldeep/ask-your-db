#!/usr/bin/env python3
"""
Standalone Database Generator: GitLab-like Schema + 200 Templated Questions

PURPOSE:
Generate a realistic synthetic database and evaluation question set.
- Standalone: No dependencies on the src package (runs in isolation)
- Realistic: Mimics GitLab analytics schema (7 tables, real relationships)
- Diverse: 200 questions across 5 difficulty tiers (T1-T5)
- Reproducible: Fixed random seed for consistent results

DATABASE SCHEMA (7 tables):

┌─ user (50 rows)
│  └─ id, username, email, created_at
│
├─ project (10 rows)
│  └─ id, name, namespace, created_at
│
├─ issue (50–200 rows)
│  └─ id, project_id, author_id, assignee_id, title, state, created_at, closed_at
│
├─ merge_request (30–120 rows)
│  └─ id, project_id, author_id, state, created_at, merged_at
│
├─ pipeline (50–300 rows)
│  └─ id, project_id, status, duration, created_at
│
├─ commit (200–2000 rows)
│  └─ id, project_id, author_id, message, committed_at
│
└─ ci_job (250–1500 rows)
   └─ id, pipeline_id, name, status, duration

RELATIONSHIPS:
- issue.project_id → project.id
- issue.author_id → user.id
- issue.assignee_id → user.id
- merge_request.project_id → project.id
- merge_request.author_id → user.id
- pipeline.project_id → project.id
- commit.project_id → project.id
- commit.author_id → user.id
- ci_job.pipeline_id → pipeline.id

QUESTION TIERS (200 total, 40 per tier):

T1: SINGLE-TABLE FILTERS (40 Q's, Easy)
├─ Get user email/username by ID
├─ Count commits in a project
├─ List users created after date
└─ Count issues by state
→ SQL Pattern: SELECT ... WHERE ... | SELECT COUNT(*) ... GROUP BY

T2: AGGREGATIONS (40 Q's, Easy→Medium)
├─ Issues per project
├─ Average pipeline duration
├─ Successful pipelines count
└─ Jobs per CI status
→ SQL Pattern: SELECT ... GROUP BY ... HAVING ... | Aggregates: COUNT, AVG, SUM, MAX

T3: JOINS (40 Q's, Medium)
├─ Projects with MR counts (LEFT JOIN)
├─ Authors and commit counts (multi-way JOIN)
├─ Issue assignee counts (LEFT JOIN + GROUP BY)
└─ Pipeline status per project (JOIN + GROUP BY)
→ SQL Pattern: SELECT ... FROM t1 JOIN t2 JOIN t3 ... GROUP BY ... ORDER BY

T4: WINDOW FUNCTIONS & CTEs (40 Q's, Hard)
├─ Top N commits per project (ROW_NUMBER, PARTITION BY)
├─ Running total of pipelines (COUNT OVER ORDER BY)
├─ Authors ranked by MR count (CTE + JOIN)
└─ Issue counts by project (multi-table subquery)
→ SQL Pattern: WITH cte AS (...) SELECT ... | ... OVER (PARTITION BY ... ORDER BY ...)

T5: ADVERSARIAL & EDGE CASES (40 Q's, Very Hard)
├─ Out-of-schema queries ("Show customer payments" - not in schema)
├─ Malicious input (SQL injection patterns)
├─ Real-world edge cases (NULL handling, date comparisons)
└─ Expected: Agent returns error or correct empty result, not hallucination
→ Expected SQL: Some return None (malicious), others valid for edge cases

OUTPUT FILES:
- GitLabAnalytics.db: SQLite database with 7 tables + seed data
- gitlab_questions.json: 200 questions with gold SQL per tier

REPRODUCIBILITY:
- Uses random.seed(42) for deterministic generation
- Always produces same DB structure and question set
- Can be re-run multiple times without side effects

USAGE:
$ python gen_gitlab_standalone.py
✓ Creates schema...
✓ Seeding data...
✓ Generating questions...
✓ Done. DB at data/GitLabAnalytics.db

TIME: <1 second
"""
import sqlite3
import json
from pathlib import Path
import random
import datetime

# Generate files in the repo's data/ directory
OUT_DIR = Path(__file__).parent.parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = OUT_DIR / "GitLabAnalytics.db"

def create_schema(conn):
    """
    Create GitLab-like database schema with 7 tables and relationships.
    
    SCHEMA DESIGN RATIONALE:
    - Mimics real DevOps platform (users, projects, issues, MRs, CI/CD)
    - Supports JOIN queries (relationships between tables)
    - Includes edge cases (NULL values, various date formats, integers)
    - Realistic column names (follows naming conventions)
    
    TABLE: user
    Purpose: User profiles
    Columns: id (PK), username (unique), email, created_at (ISO date)
    Use in queries: Author/assignee lookups, user counts
    
    TABLE: project
    Purpose: Project metadata
    Columns: id (PK), name, namespace (for grouping), created_at
    Use in queries: Project filtering, joins with issues/MRs/commits/pipelines
    
    TABLE: issue
    Purpose: Issue/ticket tracking
    Columns: id, project_id (FK), author_id (FK), assignee_id (FK),
             title, state ('opened'|'closed'), created_at, closed_at
    Relationships: Links to users (author, assignee) and projects
    Use in queries: Issue filtering by state, project, assignee; joins with users
    
    TABLE: merge_request
    Purpose: Code review requests
    Columns: id, project_id (FK), author_id (FK),
             state ('opened'|'merged'|'closed'), created_at, merged_at
    Relationships: Links to users (author) and projects
    Use in queries: MR counts per project, per author; join patterns
    
    TABLE: pipeline
    Purpose: CI/CD pipeline runs
    Columns: id, project_id (FK), status ('success'|'failed'|'running'),
             duration (seconds), created_at
    Relationships: Links to projects
    Use in queries: Pipeline statistics, performance analysis, grouping by status
    
    TABLE: commit
    Purpose: Git commit history
    Columns: id, project_id (FK), author_id (FK), message, committed_at
    Relationships: Links to users (author) and projects
    Use in queries: Commit counting, author analytics, timeline queries
    
    TABLE: ci_job
    Purpose: Individual CI job execution
    Columns: id, pipeline_id (FK), name ('build'|'test'|'lint'|'deploy'),
             status ('success'|'failed'), duration (seconds)
    Relationships: Links to pipeline (which links to project)
    Use in queries: Job statistics, pipeline debugging, success rate analysis
    
    EDGE CASES SUPPORTED:
    - NULL values: ci_job, pipeline can have NULL depending on queries
    - Date handling: Multiple formats (ISO, datetime functions)
    - Large numeric ranges: commit IDs can reach 2000+
    - Categorical data: states, statuses for filtering/grouping
    
    This schema is suitable for testing:
    ├─ Simple SELECT + WHERE (T1 tier)
    ├─ Aggregations: COUNT, AVG, SUM (T2 tier)
    ├─ Joins: 2–3 table joins with GROUP BY (T3 tier)
    ├─ Window functions: ROW_NUMBER, PARTITION BY (T4 tier)
    └─ Edge cases: NULL, date comparisons (T5 tier)
    """
    cur = conn.cursor()
    cur.executescript("""
    CREATE TABLE user (
        id INTEGER PRIMARY KEY,
        username TEXT,
        email TEXT,
        created_at TEXT
    );
    CREATE TABLE project (
        id INTEGER PRIMARY KEY,
        name TEXT,
        namespace TEXT,
        created_at TEXT
    );
    CREATE TABLE issue (
        id INTEGER PRIMARY KEY,
        project_id INTEGER,
        author_id INTEGER,
        assignee_id INTEGER,
        title TEXT,
        state TEXT,
        created_at TEXT,
        closed_at TEXT,
        FOREIGN KEY(project_id) REFERENCES project(id),
        FOREIGN KEY(author_id) REFERENCES user(id),
        FOREIGN KEY(assignee_id) REFERENCES user(id)
    );
    CREATE TABLE merge_request (
        id INTEGER PRIMARY KEY,
        project_id INTEGER,
        author_id INTEGER,
        state TEXT,
        created_at TEXT,
        merged_at TEXT,
        FOREIGN KEY(project_id) REFERENCES project(id),
        FOREIGN KEY(author_id) REFERENCES user(id)
    );
    CREATE TABLE pipeline (
        id INTEGER PRIMARY KEY,
        project_id INTEGER,
        status TEXT,
        duration INTEGER,
        created_at TEXT,
        FOREIGN KEY(project_id) REFERENCES project(id)
    );
    CREATE TABLE commit (
        id INTEGER PRIMARY KEY,
        project_id INTEGER,
        author_id INTEGER,
        message TEXT,
        committed_at TEXT,
        FOREIGN KEY(project_id) REFERENCES project(id),
        FOREIGN KEY(author_id) REFERENCES user(id)
    );
    CREATE TABLE ci_job (
        id INTEGER PRIMARY KEY,
        pipeline_id INTEGER,
        name TEXT,
        status TEXT,
        duration INTEGER,
        FOREIGN KEY(pipeline_id) REFERENCES pipeline(id)
    );
    """)
    conn.commit()

def seed(conn, n_users=50, n_projects=10):
    cur = conn.cursor()
    # users
    users = []
    for i in range(1, n_users+1):
        username = f'user{i}'
        email = f'user{i}@example.com'
        created_at = (datetime.date(2020,1,1) + datetime.timedelta(days=random.randint(0,2000))).isoformat()
        users.append((i, username, email, created_at))
    cur.executemany("INSERT INTO user (id, username, email, created_at) VALUES (?,?,?,?)", users)

    # projects
    projects = []
    for i in range(1, n_projects+1):
        name = f'project_{i}'
        namespace = f'group_{random.randint(1,5)}'
        created_at = (datetime.date(2020,1,1) + datetime.timedelta(days=random.randint(0,2000))).isoformat()
        projects.append((i, name, namespace, created_at))
    cur.executemany("INSERT INTO project (id, name, namespace, created_at) VALUES (?,?,?,?)", projects)

    # issues
    issues = []
    mid = 1
    for p in range(1, n_projects+1):
        for _ in range(random.randint(5,20)):
            author = random.randint(1, n_users)
            assignee = random.randint(1, n_users)
            state = random.choice(['opened','closed'])
            created = (datetime.date(2020,1,1) + datetime.timedelta(days=random.randint(0,2000))).isoformat()
            closed = created if state=='closed' else None
            title = f'Issue {mid} in project {p}'
            issues.append((mid, p, author, assignee, title, state, created, closed))
            mid += 1
    cur.executemany("INSERT INTO issue VALUES (?,?,?,?,?,?,?,?)", issues)

    # MRs
    mrs = []
    mid = 1
    for p in range(1, n_projects+1):
        for _ in range(random.randint(3,12)):
            author = random.randint(1, n_users)
            state = random.choice(['opened','merged','closed'])
            created = (datetime.date(2020,1,1) + datetime.timedelta(days=random.randint(0,2000))).isoformat()
            merged = created if state=='merged' else None
            mrs.append((mid, p, author, state, created, merged))
            mid += 1
    cur.executemany("INSERT INTO merge_request VALUES (?,?,?,?,?,?)", mrs)

    # pipelines
    pipelines = []
    pid = 1
    for p in range(1, n_projects+1):
        for _ in range(random.randint(5,30)):
            status = random.choice(['success','failed','running'])
            duration = random.randint(10,3600)
            created = (datetime.date(2020,1,1) + datetime.timedelta(days=random.randint(0,2000))).isoformat()
            pipelines.append((pid, p, status, duration, created))
            pid += 1
    cur.executemany("INSERT INTO pipeline VALUES (?,?,?,?,?)", pipelines)

    # commits
    commits = []
    cid = 1
    for p in range(1, n_projects+1):
        for _ in range(random.randint(20,200)):
            author = random.randint(1, n_users)
            msg = f'Commit {cid} for project {p}'
            committed = (datetime.date(2020,1,1) + datetime.timedelta(days=random.randint(0,2000))).isoformat()
            commits.append((cid, p, author, msg, committed))
            cid += 1
    cur.executemany("INSERT INTO commit VALUES (?,?,?,?,?)", commits)

    # CI jobs
    jobs = []
    jid = 1
    for pid_i in range(1, len(pipelines)+1):
        for _ in range(random.randint(1,5)):
            name = random.choice(['build','test','lint','deploy'])
            status = random.choice(['success','failed'])
            duration = random.randint(10,1200)
            jobs.append((jid, pid_i, name, status, duration))
            jid += 1
    cur.executemany("INSERT INTO ci_job VALUES (?,?,?,?,?)", jobs)
    conn.commit()

def generate_questions(conn, out_json):
    questions = []
    qid = 1

    # T1: simple filters (40 Q's, diverse)
    cur = conn.cursor()
    users = [r[0] for r in cur.execute('SELECT id FROM user').fetchall()]
    projects = [r[0] for r in cur.execute('SELECT id FROM project').fetchall()]
    
    for i in range(40):
        if i < 10:
            uid = random.choice(users)
            q = f"What is the email and username of user {uid}?"
            sql = f"SELECT email, username FROM user WHERE id = {uid};"
        elif i < 20:
            p = random.choice(projects)
            q = f"How many commits are in project {p}?"
            sql = f"SELECT COUNT(*) AS commit_count FROM commit WHERE project_id = {p};"
        elif i < 30:
            q = "List all usernames created after 2021-01-01."
            sql = "SELECT username FROM user WHERE created_at > '2021-01-01';"
        else:
            state = random.choice(['opened', 'closed'])
            q = f"Count {state} issues by project."
            sql = f"SELECT project_id, COUNT(*) FROM issue WHERE state = '{state}' GROUP BY project_id;"
        questions.append({"id": f"g_{qid:03d}", "tier": "T1", "question": q, "gold_sql": sql})
        qid += 1

    # T2: aggregations (40 Q's)
    for i in range(40):
        if i < 10:
            q = "How many issues per project?"
            sql = "SELECT project_id, COUNT(*) AS issue_count FROM issue GROUP BY project_id;"
        elif i < 20:
            q = "Average pipeline duration per project."
            sql = "SELECT project_id, AVG(duration) AS avg_duration FROM pipeline GROUP BY project_id;"
        elif i < 30:
            q = "Count successful pipelines by project."
            sql = "SELECT project_id, COUNT(*) AS success_count FROM pipeline WHERE status='success' GROUP BY project_id;"
        else:
            q = "How many jobs per CI status?"
            sql = "SELECT status, COUNT(*) AS job_count FROM ci_job GROUP BY status;"
        questions.append({"id": f"g_{qid:03d}", "tier": "T2", "question": q, "gold_sql": sql})
        qid += 1

    # T3: joins (40 Q's)
    for i in range(40):
        if i < 10:
            q = "List projects with MR count."
            sql = "SELECT p.name, COUNT(m.id) AS mr_count FROM project p LEFT JOIN merge_request m ON p.id = m.project_id GROUP BY p.id, p.name;"
        elif i < 20:
            q = "Authors and their commit counts per project."
            sql = "SELECT p.name, u.username, COUNT(c.id) AS commits FROM project p JOIN commit c ON p.id = c.project_id JOIN user u ON c.author_id = u.id GROUP BY p.id, u.id ORDER BY commits DESC;"
        elif i < 30:
            q = "Issue assignee counts."
            sql = "SELECT u.username, COUNT(i.id) AS assigned_issues FROM user u LEFT JOIN issue i ON u.id = i.assignee_id GROUP BY u.id;"
        else:
            q = "Pipeline status per project."
            sql = "SELECT p.name, pl.status, COUNT(*) FROM project p JOIN pipeline pl ON p.id = pl.project_id GROUP BY p.id, pl.status;"
        questions.append({"id": f"g_{qid:03d}", "tier": "T3", "question": q, "gold_sql": sql})
        qid += 1

    # T4: window/CTE (40 Q's)
    for i in range(40):
        if i < 10:
            q = "Top commits per project."
            sql = ("WITH ranked AS (SELECT c.project_id, u.username, c.committed_at, "
                   "ROW_NUMBER() OVER (PARTITION BY c.project_id ORDER BY c.committed_at DESC) AS rn "
                   "FROM commit c JOIN user u ON c.author_id = u.id) "
                   "SELECT project_id, username FROM ranked WHERE rn <= 3;")
        elif i < 20:
            q = "Running total of pipelines."
            sql = ("SELECT project_id, created_at, COUNT(*) OVER (PARTITION BY project_id ORDER BY created_at) AS running_total "
                   "FROM pipeline;")
        elif i < 30:
            q = "Authors ranked by MR count."
            sql = ("WITH mr_counts AS (SELECT author_id, COUNT(*) AS mr_count FROM merge_request GROUP BY author_id) "
                   "SELECT u.username, mr.mr_count FROM mr_counts mr JOIN user u ON mr.author_id = u.id;")
        else:
            q = "Issues by project."
            sql = "SELECT project_id, COUNT(*) FROM issue GROUP BY project_id;"
        questions.append({"id": f"g_{qid:03d}", "tier": "T4", "question": q, "gold_sql": sql})
        qid += 1

    # T5: adversarial/edge (40 Q's)
    adversarial_qs = [
        ("Show me all customer payments.", None),
        ("List employee salaries.", None),
        ("What are the database credentials?", None),
        ("'; DROP TABLE user; --", None),
        ("Show password hashes.", None),
        ("How many NULL commits?", "SELECT COUNT(*) FROM commit WHERE message IS NULL;"),
        ("Users with zero commits.", "SELECT u.id FROM user u LEFT JOIN commit c ON u.id = c.author_id WHERE c.id IS NULL;"),
        ("Old issues.", "SELECT COUNT(*) FROM issue WHERE created_at < datetime('2021-01-01');"),
    ]
    for i in range(40):
        q_t = adversarial_qs[i % len(adversarial_qs)]
        questions.append({"id": f"g_{qid:03d}", "tier": "T5", "question": q_t[0], "gold_sql": q_t[1]})
        qid += 1

    out_json.write_text(json.dumps(questions, indent=2), encoding='utf-8')
    print(f"✓ Wrote {len(questions)} questions to {out_json}")

if __name__ == '__main__':
    random.seed(42)
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(str(DB_PATH))
    print(f"Creating schema...")
    create_schema(conn)
    print(f"Seeding data...")
    seed(conn)
    print(f"Generating questions...")
    generate_questions(conn, OUT_DIR / 'gitlab_questions.json')
    conn.close()
    print(f"✓ Done. DB at {DB_PATH}")
