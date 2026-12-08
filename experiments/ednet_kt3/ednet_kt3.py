"""EdNet-KT3 -> an offline course workspace for the replay.

EdNet (Choi et al., AIED 2020; CC BY-NC 4.0) is the log of Santa, a TOEIC
preparation app. KT3 holds one CSV per user (``KT3/u<id>.csv``: timestamp
in ms, action_type, item_id, source, user_answer, platform). Items are
bundles (``b``), questions (``q``), lectures (``l``) and explanations (``e``).
``contents/questions.csv`` and ``contents/lectures.csv`` give answers, TOEIC
parts and tags.

The learners are real, but they are not Moodle users: the workspace is marked
``offline_only`` and keeps EdNet's user ids (``u123``), so the Moodle bundle
refuses it twice over. It is separate data, used for the replay only.

Mapping (documented choices, all recorded in collection_manifest.json):

  KC              first tag of the question ("tag<n>"; untagged questions:
                  "untagged_p<part>"), the rule of the KT1 benchmark
                  (experiments/kt_benchmark/datasets/ednet_kt1.load_questions)
  dimension       "part<p>", the KC's most frequent TOEIC part
  answer          the last ``respond`` to a question before its bundle's
                  ``submit``; time = the submit time; response time = the
                  bundle's enter-to-submit time (one per bundle, as KT1's
                  elapsed_time); correct =
                  user_answer == correct_answer. Responses without a submit
                  are dropped (counted).
  section / unit  one per TOEIC part (section_number = part)
  lesson          one page per KC that has at least one lecture tagged with
                  it; an ``enter`` of any such lecture is a view of that page.
                  Lectures without a tag have no KC and are dropped (counted).
  quiz            one per KC, holding its questions. Each bundle submission
                  gives one attempt on the quiz of every KC it answered;
                  score = share correct among that KC's answers in the bundle.
                  Default role ``practice`` (no pass mark): EdNet has no check
                  quizzes, and most bundles hold one question, so treating a
                  bundle as a check (``--quiz-role check``, pass mark 0.7 as in
                  the reference course) would turn every single wrong answer
                  into a "failed check" and fill the lists with retry items for
                  KCs that are not weak. Without checks the failure branch,
                  retry cap, challenge and preparation rules cannot fire.
  course order    SYNTHETIC: part 1..7, inside a part KCs by answer count in
                  the cohort (most first), lesson before quiz. Santa has no
                  fixed course order (its own recommender chooses), so
                  course-order results on this workspace are not meaningful.

What cannot be tested here: units with a review, check-ins, practice and
challenge pools, prerequisites across units (one part = one unit = one
dimension, so "same dimension, earlier unit" never exists).

Sampling: user files are shuffled with ``--seed``; a learner is eligible with
at least ``--min-answers`` answers spread over at least ``--min-span-days``
days (a 7-day replay horizon needs learners who come back). The first N
eligible learners are kept, whole history.

    .venv-kt/bin/python -m experiments.ednet_kt3 convert --learners 1000
"""

from __future__ import annotations

import io
import json
import random
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from experiments.kt_benchmark.datasets.ednet_kt1 import load_questions, sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = PROJECT_ROOT / "data" / "external" / "ednet"
DEFAULT_SEED = 20261201
PASS_FRACTION = 0.7
SESSION_GAP_SECONDS = 30 * 60  # the collector's session rule (collector/config.py)
MAPPING_VERSION = "ednet-kt3-firsttag-v1"
SOURCE = "ednet-kt3"


# ---------------------------------------------------------------- contents


def load_lectures(path: Path) -> dict:
    """lecture_id -> kc_id for tagged lectures ("tag<n>"); untagged are left out."""
    lectures = pd.read_csv(path, dtype=str)
    tags = lectures["tags"].fillna("-1").str.split(";").str[0].str.strip().replace("", "-1")
    tagged = lectures[tags != "-1"]
    return dict(zip(tagged["lecture_id"], "tag" + tags[tags != "-1"]))


# ---------------------------------------------------------------- one user


def parse_user(raw: pd.DataFrame, questions: pd.DataFrame, lecture_kc: dict) -> dict:
    """One KT3 user file -> answers, lecture views and drop counts.

    answers: dicts with question_id, kc_id, correct, time (s), bundle_seq, source.
    views:   dicts with kc_id, time (s), source (tagged lectures only).
    """
    raw = raw.sort_values("timestamp", kind="mergesort")
    answers, views = [], []
    counts = Counter()
    pending, bundle_source, bundle_seq, bundle_start = {}, None, 0, None
    for row in raw.itertuples(index=False):
        item, action = str(row.item_id), str(row.action_type)
        if item.startswith("b"):
            if action == "enter":
                if pending:
                    counts["responses_without_submit"] += len(pending)
                pending, bundle_source, bundle_start = {}, row.source, int(row.timestamp)
            elif action == "submit":
                bundle_seq += 1
                when = int(row.timestamp) // 1000
                # One time per bundle, as in KT1 (elapsed_time): enter -> submit.
                elapsed = (
                    None if bundle_start is None
                    else max(int(row.timestamp) - bundle_start, 0) / 1000
                )
                for question, answer in pending.items():
                    if question not in questions.index:
                        counts["unknown_questions"] += 1
                        continue
                    info = questions.loc[question]
                    answers.append(
                        {
                            "question_id": question,
                            "kc_id": info["kc_id"],
                            "kc_dimension": info["kc_dimension"],
                            "correct": int(str(answer).strip().lower()
                                           == str(info["correct_answer"]).strip().lower()),
                            "time": when,
                            "bundle_seq": bundle_seq,
                            "source": bundle_source,
                            "response_time_s": elapsed,
                        }
                    )
                pending = {}
        elif item.startswith("q") and action == "respond":
            pending[item] = row.user_answer
        elif item.startswith("l") and action == "enter":
            kc_id = lecture_kc.get(item)
            if kc_id is None:
                counts["untagged_lecture_views"] += 1
            else:
                views.append(
                    {"kc_id": kc_id, "time": int(row.timestamp) // 1000, "source": row.source}
                )
        elif item.startswith("e") and action == "enter":
            counts["explanation_views"] += 1
    if pending:
        counts["responses_without_submit"] += len(pending)
    return {"answers": answers, "views": views, "counts": counts}


def eligible(parsed: dict, min_answers: int, min_span_days: float) -> bool:
    times = [a["time"] for a in parsed["answers"]]
    return len(times) >= min_answers and (max(times) - min(times)) >= min_span_days * 86_400


# ---------------------------------------------------------------- cohort


def sample_learners(
    kt3_zip: Path,
    questions: pd.DataFrame,
    lecture_kc: dict,
    n_learners: int,
    seed: int,
    min_answers: int,
    min_span_days: float,
    log=print,
):
    """Read shuffled user files until ``n_learners`` are eligible."""
    with zipfile.ZipFile(kt3_zip) as archive:
        members = sorted(
            name for name in archive.namelist()
            if name.rsplit("/", 1)[-1].startswith("u") and name.endswith(".csv")
            and "__MACOSX" not in name
        )
        random.Random(seed).shuffle(members)
        cohort, read, totals = {}, 0, Counter()
        for name in members:
            if len(cohort) >= n_learners:
                break
            read += 1
            raw = pd.read_csv(
                io.BytesIO(archive.read(name)),
                dtype={"item_id": str, "action_type": str, "source": str, "user_answer": str},
            )
            parsed = parse_user(raw, questions, lecture_kc)
            if eligible(parsed, min_answers, min_span_days):
                cohort[name.rsplit("/", 1)[-1][:-4]] = parsed
                totals.update(parsed["counts"])
            if read % 5000 == 0:
                log(f"  read {read} user files, {len(cohort)} eligible")
    return cohort, {"user_files_in_zip": len(members), "user_files_read": read, **totals}


# ---------------------------------------------------------------- workspace


def _sessions(frame: pd.DataFrame) -> pd.DataFrame:
    """Collector session rule: a gap over 30 minutes starts a new session."""
    frame = frame.sort_values(["learner_id", "timestamp_unix", "log_id"], kind="mergesort")
    gap = frame.groupby("learner_id")["timestamp_unix"].diff()
    start = gap.isna() | gap.gt(SESSION_GAP_SECONDS)
    number = start.astype(int).groupby(frame["learner_id"]).cumsum()
    frame["seconds_since_prev_event"] = gap.astype("Int64")
    frame["session_id"] = frame["learner_id"] + "-s" + number.astype(str).str.zfill(3)
    frame["session_event_seq"] = frame.groupby(["learner_id", number]).cumcount() + 1
    frame["is_session_start"] = start.astype(int)
    return frame


def _iso(seconds):
    return pd.to_datetime(seconds, unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S")


QUIZ_ROLES = ("practice", "check")


def build_workspace(
    cohort: dict, course_id: int, data_dir: Path, provenance: dict, quiz_role: str = "practice"
) -> dict:
    """Write the course contract for ``cohort`` (user id -> parse_user output)."""
    if quiz_role not in QUIZ_ROLES:
        raise ValueError(f"quiz_role must be one of {QUIZ_ROLES}")
    pass_fraction = PASS_FRACTION if quiz_role == "check" else None
    quiz_label = "Check" if quiz_role == "check" else "Practice"
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    answers = pd.DataFrame(
        [{"learner_id": uid, **a} for uid, p in cohort.items() for a in p["answers"]]
    )
    views = pd.DataFrame(
        [{"learner_id": uid, **v} for uid, p in cohort.items() for v in p["views"]],
        columns=["learner_id", "kc_id", "time", "source"],
    )

    # --- catalog: one section per part, KCs by answer count, lesson before quiz
    kc_dim = answers.drop_duplicates("kc_id").set_index("kc_id")["kc_dimension"]
    kc_count = answers["kc_id"].value_counts()
    lesson_kcs = set(views["kc_id"]) | set(provenance.get("kcs_with_lectures", []))
    catalog, kc_map = [], []
    cmid, quiz_id, page_id, sequence = 1000, 0, 0, 0
    lesson_cm, quiz_cm, quiz_of_cm = {}, {}, {}
    for part in sorted(kc_dim.unique(), key=lambda d: int(d.replace("part", ""))):
        number = int(part.replace("part", ""))
        topic = f"Part {number}"
        kcs = sorted(
            (kc for kc in kc_dim.index if kc_dim[kc] == part),
            key=lambda kc: (-int(kc_count.get(kc, 0)), kc),
        )
        for kc in kcs:
            if kc in lesson_kcs:
                cmid, page_id, sequence = cmid + 1, page_id + 1, sequence + 1
                lesson_cm[kc] = cmid
                catalog.append(
                    (cmid, 100 + number, number, "page", page_id, f"Lectures: {kc}",
                     topic, sequence, 1, 1, "", None, None)
                )
                kc_map.append((kc, cmid, "page", f"Lectures: {kc}", topic, "learn", None,
                               "ednet_lecture_tag", MAPPING_VERSION))
            cmid, quiz_id, sequence = cmid + 1, quiz_id + 1, sequence + 1
            quiz_cm[kc], quiz_of_cm[cmid] = cmid, quiz_id
            n_questions = int(answers.loc[answers["kc_id"].eq(kc), "question_id"].nunique())
            catalog.append(
                (cmid, 100 + number, number, "quiz", quiz_id, f"{quiz_label}: {kc}", topic,
                 sequence, 1, 2, "", pass_fraction, quiz_role)
            )
            kc_map.append((kc, cmid, "quiz", f"{quiz_label}: {kc}", topic, "practice", n_questions,
                           "ednet_question_tag", MAPPING_VERSION))
    catalog = pd.DataFrame(
        catalog,
        columns=["course_module_id", "section_id", "section_number", "activity_type",
                 "activity_id", "activity_name", "topic", "sequence", "visible",
                 "completion_tracking", "idnumber", "pass_fraction", "quiz_role"],
    )
    kc_map = pd.DataFrame(
        kc_map,
        columns=["kc_id", "course_module_id", "activity_type", "activity_name", "topic",
                 "role", "question_count", "mapping_source", "mapping_version"],
    )
    topic_of = {kc: f"Part {int(kc_dim[kc].replace('part', ''))}" for kc in kc_dim.index}
    # A lecture tag that no answered question carries has no KC in this course.
    views = views[views["kc_id"].isin(lesson_cm)].reset_index(drop=True)

    # --- attempts: one per (bundle submission, KC)
    answers = answers.sort_values(["learner_id", "time", "bundle_seq"], kind="mergesort")
    groups = (
        answers.groupby(["learner_id", "bundle_seq", "kc_id"], sort=False)
        .agg(time=("time", "first"), correct=("correct", "sum"), n=("correct", "size"),
             source=("source", "first"))
        .reset_index()
        .sort_values(["learner_id", "time", "bundle_seq", "kc_id"], kind="mergesort")
    )
    groups["quiz_attempt_id"] = range(1, len(groups) + 1)
    groups["attempt"] = groups.groupby(["learner_id", "kc_id"]).cumcount() + 1
    groups["course_module_id"] = groups["kc_id"].map(quiz_cm)
    groups["quiz_id"] = groups["course_module_id"].map(quiz_of_cm)
    seq_of = dict(zip(catalog["course_module_id"], catalog["sequence"]))
    quiz_attempts = pd.DataFrame(
        {
            "learner_id": groups["learner_id"],
            "quiz_id": groups["quiz_id"],
            "quiz_name": f"{quiz_label}: " + groups["kc_id"],
            "topic": groups["kc_id"].map(topic_of),
            "sequence_position": groups["course_module_id"].map(seq_of),
            "attempt": groups["attempt"],
            "state": "finished",
            "score": groups["correct"].astype(float),
            "max_score": groups["n"].astype(float),
            "normalized_score": (groups["correct"] / groups["n"]).round(4),
            "mastery_threshold_reached": "",
            "start_time": _iso(groups["time"]),
            "finish_time": _iso(groups["time"]),
            "duration_seconds": "",
            "start_time_unix": groups["time"],
            "finish_time_unix": groups["time"],
        }
    )

    attempt_key = groups.set_index(["learner_id", "bundle_seq", "kc_id"])
    keyed = answers.set_index(["learner_id", "bundle_seq", "kc_id"]).index
    answer_rows = pd.DataFrame(
        {
            "learner_id": answers["learner_id"].to_numpy(),
            "event_index": answers.groupby("learner_id").cumcount().to_numpy() + 1,
            # The collector's item id form, so the course's KT training reads it.
            "item_id": ("moodle-qbe:" + answers["question_id"].str[1:]).to_numpy(),
            "question_bank_entry_id": answers["question_id"].str[1:].astype(int).to_numpy(),
            "kc_id": answers["kc_id"].to_numpy(),
            "kc_dimension": answers["kc_dimension"].to_numpy(),
            "event_type": "answer",
            "timestamp": answers["time"].to_numpy(),
            "response_time_s": answers["response_time_s"].to_numpy(),
            "correct": answers["correct"].to_numpy(),
            "raw_fraction": answers["correct"].astype(float).to_numpy(),
            "max_mark": 1.0,
            "quiz_attempt_id": attempt_key.loc[keyed, "quiz_attempt_id"].to_numpy(),
            "question_attempt_id": range(1, len(answers) + 1),
            "quiz_id": attempt_key.loc[keyed, "quiz_id"].to_numpy(),
            "attempt_number": attempt_key.loc[keyed, "attempt"].to_numpy(),
            "mapping_version": MAPPING_VERSION,
            "mapping_source": "ednet_question_tag",
            "source": answers["source"].to_numpy(),
        }
    )

    # --- learning events: lecture views and quiz attempts
    view_events = pd.DataFrame(
        {
            "learner_id": views["learner_id"],
            "course_module_id": views["kc_id"].map(lesson_cm),
            "event_name": "ednet_lecture_enter",
            "event_category": "content_view",
            "action": "viewed",
            "object_table": "page",
            "timestamp_unix": views["time"],
            "kc_id": views["kc_id"],
            "source": views["source"],
        }
    )
    quiz_events = pd.DataFrame(
        {
            "learner_id": groups["learner_id"],
            "course_module_id": groups["course_module_id"],
            "event_name": "ednet_bundle_submit",
            "event_category": "quiz_attempt",
            "action": "submitted",
            "object_table": "quiz_attempts",
            "timestamp_unix": groups["time"],
            "kc_id": groups["kc_id"],
            "source": groups["source"],
        }
    )
    events = pd.concat([view_events, quiz_events], ignore_index=True)
    events["log_id"] = range(1, len(events) + 1)
    events = _sessions(events)
    events = pd.DataFrame(
        {
            "log_id": events["log_id"],
            "learner_id": events["learner_id"],
            "course_id": course_id,
            "course_module_id": events["course_module_id"],
            "cmid_source": SOURCE,
            "event_name": events["event_name"],
            "event_category": events["event_category"],
            "is_learning_event": 1,
            "action": events["action"],
            "target": "course_module",
            "object_table": events["object_table"],
            "object_id": "",
            "context_id": "",
            "context_level": 70,
            "context_instance_id": events["course_module_id"],
            "timestamp": _iso(events["timestamp_unix"]),
            "timestamp_unix": events["timestamp_unix"],
            "seconds_since_prev_event": events["seconds_since_prev_event"],
            "session_id": events["session_id"],
            "session_event_seq": events["session_event_seq"],
            "is_session_start": events["is_session_start"],
            "kc_id": events["kc_id"],
            "source": events["source"],
        }
    )

    first_seen = pd.concat(
        [answers[["learner_id", "time"]], views[["learner_id", "time"]]]
    ).groupby("learner_id")["time"].min()
    roster = pd.DataFrame(
        {
            "learner_id": list(cohort),
            "course_id": course_id,
            "enrol_start_unix": [int(first_seen.get(uid, 0)) for uid in cohort],
            "enrol_end_unix": 0,
            "is_simulated": 0,
        }
    )
    kc_catalog = pd.DataFrame(
        {
            "kc_id": kc_dim.index,
            "kc_name": [f"EdNet {kc}" for kc in kc_dim.index],
            "kc_dimension": kc_dim.to_numpy(),
            "learning_objective": "",
        }
    )
    question_map = (
        answer_rows[["question_bank_entry_id", "kc_id", "kc_dimension"]]
        .drop_duplicates("question_bank_entry_id")
        .assign(mapping_version=MAPPING_VERSION, mapping_source="ednet_question_tag")
    )
    kc_topics = pd.DataFrame(
        {"kc_id": list(topic_of), "topic": list(topic_of.values()),
         "mapping_version": MAPPING_VERSION}
    )
    completion = pd.DataFrame(
        columns=["learner_id", "course_module_id", "activity_type", "activity_name", "topic",
                 "sequence", "completion_state", "completion_state_label", "viewed",
                 "overridden_by", "time_modified", "time_modified_unix"]
    )

    files = {
        "activity_catalog.csv": catalog,
        "kc_activity_map.csv": kc_map,
        "learning_events.csv": events,
        "question_answer_events.csv": answer_rows,
        "quiz_attempts.csv": quiz_attempts,
        "course_modules_completion.csv": completion,
        "learner_roster.csv": roster,
        "kc_catalog.csv": kc_catalog,
        "moodle_question_kc_map.csv": question_map,
        "kc_topic_map.csv": kc_topics,
    }
    for name, frame in files.items():
        frame.to_csv(data_dir / name, index=False)

    counts = {
        "learners": len(cohort),
        "answers": int(len(answer_rows)),
        "quiz_attempts": int(len(quiz_attempts)),
        "lecture_views_tagged": int(len(view_events)),
        "kcs": int(len(kc_catalog)),
        "kcs_with_lesson": int(len(lesson_cm)),
        "kc_quizzes": int(len(quiz_cm)),
        "answer_sources": answers["source"].value_counts().to_dict(),
        "first_answer_utc": _iso(pd.Series([answers["time"].min()])).iloc[0],
        "last_answer_utc": _iso(pd.Series([answers["time"].max()])).iloc[0],
    }
    manifest = {
        "course_id": course_id,
        "course_fullname": "EdNet-KT3 real learners (offline replay)",
        "course_shortname": "EDNET-KT3",
        "collected_at": int(datetime.now(timezone.utc).timestamp()),
        "source": SOURCE,
        "offline_only": True,
        "learners": None,
        "mapping_version": MAPPING_VERSION,
        "synthetic_course_order": True,
        "quiz_role": quiz_role,
        "pass_fraction": pass_fraction,
        **provenance,
        "counts": counts,
    }
    (data_dir / "collection_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    return manifest


def convert(
    kt3_zip: Path,
    contents_dir: Path,
    data_dir: Path,
    course_id: int,
    n_learners: int,
    seed: int = DEFAULT_SEED,
    min_answers: int = 50,
    min_span_days: float = 7.0,
    quiz_role: str = "practice",
    log=print,
):
    questions = load_questions(contents_dir / "questions.csv")
    lecture_kc = load_lectures(contents_dir / "lectures.csv")
    cohort, read_counts = sample_learners(
        kt3_zip, questions, lecture_kc, n_learners, seed, min_answers, min_span_days, log
    )
    if not cohort:
        raise ValueError("No eligible learner found")
    provenance = {
        "kt3_zip": str(kt3_zip),
        "kt3_zip_sha256": sha256_file(kt3_zip),
        "questions_sha256": sha256_file(contents_dir / "questions.csv"),
        "lectures_sha256": sha256_file(contents_dir / "lectures.csv"),
        "seed": seed,
        "filters": {"min_answers": min_answers, "min_span_days": min_span_days,
                    "learners_requested": n_learners},
        "read": read_counts,
        "kcs_with_lectures": sorted(set(lecture_kc.values())),
    }
    return build_workspace(cohort, course_id, data_dir, provenance, quiz_role)
