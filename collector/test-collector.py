"""Connection check: python collector/test-collector.py (same MOODLE_* settings as the collector)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from collector import connect  # noqa: E402
from collector.config import t  # noqa: E402

conn = connect()
cursor = conn.cursor()
cursor.execute("SELECT DATABASE(), VERSION()")
database, version = cursor.fetchone()
print("Database:", database)
print("MariaDB version:", version)
cursor.execute(f"SELECT COUNT(*) FROM {t('logstore_standard_log')}")
print("Total Moodle log events:", cursor.fetchone()[0])
cursor.close()
conn.close()
