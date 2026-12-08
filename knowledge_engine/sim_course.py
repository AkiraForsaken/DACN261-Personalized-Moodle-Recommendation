"""The course a simulation runs on: its KCs, questions, topics and quiz structure.

Either a small synthetic course (``make_course``) or the KCs, questions and
topics of a collector export (``load_course``); for a course with quiz roles
(moodle_setup layout kc), its units in course order (``_unit_structure``).
See ``knowledge_engine.simulator`` for what simulated data proves and does not.
"""

from pathlib import Path

import pandas as pd

from .data import KC_CATALOG_FILE, QUESTION_KC_MAP_FILE

KC_TOPIC_MAP_FILE = "kc_topic_map.csv"
SIMULATED_COURSE_ID = 0
# Quiz roles of moodle_setup layout kc (placement or check-in, practice,
# check, review, challenge). A course with any of these is simulated unit by unit.
UNIT_ROLES = ("checkin", "placement", "practice")
# A unit's entry quiz, taken once before its KCs: the placement quiz (layout
# kc) or a check-in (courses that use one).
ENTRY_ROLES = ("placement", "checkin")


def make_course(
    n_topics=6,
    dimensions=("grammar", "vocabulary", "reading", "writing"),
    questions_per_kc=10,
):
    """A synthetic course: one KC per topic and dimension."""
    catalog, question_map, topic_map = [], [], []
    version = f"sim-course-{n_topics}x{len(dimensions)}x{questions_per_kc}"
    entry_id = 0
    for topic_index in range(1, n_topics + 1):
        topic = f"Unit {topic_index}"
        for dimension in dimensions:
            kc_id = f"SIM-KC{len(catalog) + 1:03d}"
            catalog.append(
                {
                    "kc_id": kc_id,
                    "kc_name": f"{topic} {dimension}",
                    "kc_dimension": dimension,
                    "learning_objective": f"Simulated {dimension} objective for {topic}.",
                }
            )
            topic_map.append(
                {"kc_id": kc_id, "topic": topic, "mapping_version": version}
            )
            for _ in range(questions_per_kc):
                entry_id += 1
                question_map.append(
                    {
                        "question_bank_entry_id": str(entry_id),
                        "kc_id": kc_id,
                        "kc_dimension": dimension,
                        "mapping_version": version,
                        "mapping_source": "simulator",
                    }
                )
    return pd.DataFrame(catalog), pd.DataFrame(question_map), pd.DataFrame(topic_map)


def load_course(course_dir):
    """Reuse the KCs, questions and topics of a collector export."""
    course_dir = Path(course_dir)
    catalog = pd.read_csv(course_dir / KC_CATALOG_FILE, dtype="string")
    question_map = pd.read_csv(course_dir / QUESTION_KC_MAP_FILE, dtype="string")
    topic_file = course_dir / KC_TOPIC_MAP_FILE
    topic_map = (
        pd.read_csv(topic_file, dtype="string")
        if topic_file.is_file()
        else pd.DataFrame(columns=["kc_id", "topic", "mapping_version"])
    )
    if catalog.empty or question_map.empty:
        raise ValueError(f"{course_dir} has no KCs or no mapped questions to simulate")
    return catalog, question_map, topic_map


def _topic_groups(catalog, question_map, topic_map):
    """Ordered list of (topic, [kc_id]) covering every KC that has questions."""
    usable = set(question_map["kc_id"])
    groups = {}
    for kc_id, topic in topic_map[["kc_id", "topic"]].itertuples(index=False):
        if kc_id in usable:
            groups.setdefault(str(topic), []).append(str(kc_id))
    placed = {kc for kcs in groups.values() for kc in kcs}
    for kc_id, dimension in catalog[["kc_id", "kc_dimension"]].itertuples(index=False):
        if kc_id in usable and kc_id not in placed:
            groups.setdefault(f"Unmapped topic: {dimension}", []).append(str(kc_id))
    return list(groups.items())



def _pass_fraction(quiz, default):
    """Share of the marks a quiz needs to count as passed."""
    grade, gradepass = quiz.get("grade"), quiz.get("gradepass")
    if grade and gradepass:
        return float(gradepass) / float(grade)
    return default



def _quiz_kcs(quiz):
    """KCs a quiz asks about: its fixed entries and its random slots, in order."""
    kcs = [str(entry["kc_id"]) for entry in quiz.get("entries", [])]
    kcs += [str(slot["kc_id"]) for slot in quiz.get("random_slots", [])]
    return list(dict.fromkeys(kcs))


def _unit_structure(quizzes):
    """Units in course order: check-in, (KC, practice, check) per KC, review.

    Also returns ``{kc_id: challenge quiz}``. Built from quiz roles only.
    """
    units, challenges = {}, {}
    practice_of, order = {}, []
    for quiz in quizzes:
        role, section = quiz.get("role") or "check", int(quiz.get("section") or 0)
        kcs = _quiz_kcs(quiz)
        if role == "challenge":
            if kcs:
                challenges.setdefault(kcs[0], quiz)
            continue
        if role == "practice":
            if kcs:
                practice_of.setdefault(kcs[0], quiz)
            continue
        unit = units.setdefault(section, {"entry": None, "kcs": [], "review": None})
        if section not in order:
            order.append(section)
        if role in ENTRY_ROLES:
            unit["entry"] = unit["entry"] or quiz
        elif role == "review":
            unit["review"] = unit["review"] or quiz
        elif kcs:  # a check quiz: one KC in this layout
            unit["kcs"].append([kcs[0], None, quiz])
    for section in order:
        for block in units[section]["kcs"]:
            block[1] = practice_of.get(block[0])
    usable = [
        {"section": section, **units[section]} for section in order if units[section]["kcs"]
    ]
    return usable, challenges

