"""Download Chinook SQL dump and load into data/Chinook.db using stdlib only."""
import sqlite3
import sys
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/lerocha/chinook-database/master/ChinookDatabase/DataSources/Chinook_Sqlite.sql"
DB = Path("data/Chinook.db")

DB.parent.mkdir(parents=True, exist_ok=True)
if DB.exists():
    DB.unlink()

print(f"Downloading {URL} ...")
sql = urllib.request.urlopen(URL).read().decode("utf-8-sig")
print(f"  got {len(sql):,} bytes")

conn = sqlite3.connect(DB)
conn.executescript(sql)
conn.commit()
n = conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'").fetchone()[0]
print(f"Created {DB} with {n} tables")
conn.close()
