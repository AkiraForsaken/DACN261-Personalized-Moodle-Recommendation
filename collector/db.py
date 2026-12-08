"""
Database-adjacent helpers: cursor queries, participant/role filtering, CSV output.

Functions take an open DB-API cursor as an argument; this module never opens a
connection itself, so it can be exercised with a fake cursor in tests.
"""

import csv
import json
import os
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .config import (
    INCLUDE_ROLES,
    LOCAL_TZ,
    QUESTION_KC_MAP_NAME,
    QUESTION_KC_MAPPING_OVERRIDE,
    t,
)

class _PerThread(threading.local):
    """A tiny mapping whose values belong to the calling thread.

    The engine service runs one collection per course in its own thread; a
    plain module-level dict would let one course's run redirect another's
    files into its own workspace.
    """

    def __init__(self):
        self.values = {"dir": None}

    def __contains__(self, key):
        return key in self.values

    def __getitem__(self, key):
        return self.values[key]

    def get(self, key, default=None):
        return self.values.get(key, default)

    def __setitem__(self, key, value):
        self.values[key] = value

    def __delitem__(self, key):
        del self.values[key]


# The directory of the current collection run of this thread (set by
# run_collection).
_OUTPUT = _PerThread()


def set_output_dir(path):
    """Direct every CSV of this run to ``path``."""
    _OUTPUT["dir"] = Path(path)
    return _OUTPUT["dir"]


def output_dir():
    if _OUTPUT["dir"] is None:
        raise RuntimeError("No output directory: call set_output_dir() or run_collection()")
    return _OUTPUT["dir"]


def question_kc_mapping_file():
    """The curated crosswalk if one is configured, else this run's derived map."""
    if QUESTION_KC_MAPPING_OVERRIDE:
        return Path(QUESTION_KC_MAPPING_OVERRIDE)
    return output_dir() / QUESTION_KC_MAP_NAME

# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def unix_to_local(value):
    if value in (None, 0):
        return ""
    dt = datetime.fromtimestamp(int(value), tz=timezone.utc)
    return dt.astimezone(LOCAL_TZ).strftime("%Y-%m-%d %H:%M:%S")


def write_csv(filename, rows, fieldnames):
    directory = output_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    # Written beside the target, then swapped in: a reader never sees half a file.
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)
    print(f"Wrote {len(rows):,} rows -> {path}")


def write_json(filename, payload):
    directory = output_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    print(f"Wrote {path}")


def table_exists(cursor, table_name):
    cursor.execute(
        """
        SELECT COUNT(*)
        FROM information_schema.tables
        WHERE table_schema = DATABASE() AND table_name = ?
        """,
        (table_name,),
    )
    row = cursor.fetchone()
    return bool(row and row[0])


def existing_columns(cursor, table_name):
    cursor.execute(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = DATABASE() AND table_name = ?
        """,
        (table_name,),
    )
    return {r[0].lower() for r in cursor.fetchall()}


def choose_course(cursor, course_id=None):
    """``(id, fullname, shortname)`` of ``course_id``, else of the first visible course."""
    if course_id not in (None, ""):
        if int(course_id) <= 1:
            raise RuntimeError(f"Not a course: {course_id} (id 1 is the site front page)")
        cursor.execute(
            f"SELECT id, fullname, shortname FROM {t('course')} WHERE id = ?",
            (int(course_id),),
        )
    else:
        cursor.execute(f"""
            SELECT id, fullname, shortname
            FROM {t('course')}
            WHERE id > 1 AND visible = 1
            ORDER BY id
            LIMIT 1
        """)

    row = cursor.fetchone()
    if not row:
        raise RuntimeError("No course found. Set MOODLE_COURSE_ID.")
    print(f"Using course {row[0]}: {row[1]} ({row[2]})")
    return row


# --------------------------------------------------------------------------
# Participants (role filtering)
# --------------------------------------------------------------------------


def resolve_participants(cursor, course_id):
    """
    Return (userid_filter, role_map).

    userid_filter is None when no filtering should be applied (the filter is
    disabled), otherwise the set of user IDs holding one of INCLUDE_ROLES in
    this course's context (empty when nobody does).
    """
    cursor.execute(
        f"""
        SELECT ra.userid, r.shortname
        FROM {t('role_assignments')} ra
        JOIN {t('role')} r ON r.id = ra.roleid
        JOIN {t('context')} ctx ON ctx.id = ra.contextid
        WHERE ctx.contextlevel = 50 AND ctx.instanceid = ?
        """,
        (course_id,),
    )
    role_map = defaultdict(set)
    for user_id, shortname in cursor.fetchall():
        role_map[user_id].add(shortname)

    if role_map:
        summary = ", ".join(
            f"{uid}({'/'.join(sorted(roles))})"
            for uid, roles in sorted(role_map.items())
        )
        print(f"Course participants: {summary}")
    else:
        print("Course participants: no course-level role assignments found.")

    if INCLUDE_ROLES.strip().lower() in ("all", "", "none"):
        print("Role filter: disabled (MOODLE_INCLUDE_ROLES=all)")
        return None, role_map

    wanted = {r.strip().lower() for r in INCLUDE_ROLES.split(",") if r.strip()}
    keep = {
        uid for uid, roles in role_map.items() if {r.lower() for r in roles} & wanted
    }

    if not keep:
        # Fail closed: exporting every participant would turn teachers and
        # managers into learners. A course without learners exports none.
        print(
            f"Role filter: no users matched {sorted(wanted)} - exporting no learners. "
            "Check role assignments (they may sit at category level), or set "
            "MOODLE_INCLUDE_ROLES=all to disable the filter."
        )
        return set(), role_map

    print(f"Role filter: keeping {sorted(keep)} (roles: {sorted(wanted)})")
    return keep, role_map
