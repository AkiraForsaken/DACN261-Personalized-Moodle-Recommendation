"""The course as the recommender sees it: ordered activities and KC links.

Built from two collector exports, with no hand-maintained mapping:

    activity_catalog.csv   every course module, in course order (``sequence``),
                           with each quiz's ``quiz_role`` (check, practice,
                           checkin, review, challenge, placement; missing =
                           check)
    kc_activity_map.csv    KC -> lesson (role ``learn``) and KC -> quiz that
                           practises it (role ``practice``)

A KC's quiz (``quiz_of_kc``, the one a failure is retried in and that marks
the KC as passed) is always a check quiz. Practice and challenge quizzes of a
KC are kept apart (``practice_of_kc``, ``challenge_of_kc``); check-in and
review quizzes are reachable only through course order. A unit's placement
quiz (``placement_of_section``) is course order too, and the unit's other
activities wait for it. A course without quiz roles has only check quizzes.

Only activities a learner can be sent to are kept: visible, and tracked for
completion when the course uses completion tracking (which excludes the forum
and the question bank).
"""

from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path

import pandas as pd

ROLE_LEARN = "learn"
ROLE_PRACTICE = "practice"
# Quiz roles (collector.collect_activities.quiz_role).
QUIZ_CHECK, QUIZ_PRACTICE, QUIZ_CHECKIN = "check", "practice", "checkin"
QUIZ_REVIEW, QUIZ_CHALLENGE = "review", "challenge"
QUIZ_PLACEMENT = "placement"
NON_LEARNING_TYPES = {"forum", "qbank", "label"}
PREREQUISITES_FILE = "kc_prerequisites.csv"
PREREQUISITE_SOURCE_DAG = "explicit_dag"
PREREQUISITE_SOURCE_DIMENSION = "dimension_earlier_unit"


@dataclass(frozen=True)
class Activity:
    module_id: int
    activity_type: str
    name: str
    topic: str
    section: int
    sequence: int


@dataclass
class CourseGraph:
    """Activities in course order plus the KC links between them."""

    activities: list  # recommendable activities, in course order
    by_module: dict = field(default_factory=dict)  # module_id -> Activity
    lesson_of_kc: dict = field(default_factory=dict)  # kc_id -> lesson module_id
    quiz_of_kc: dict = field(default_factory=dict)  # kc_id -> check quiz module_id
    kcs_of_quiz: dict = field(default_factory=dict)  # quiz module_id -> [kc_id], any role
    role_of_quiz: dict = field(default_factory=dict)  # quiz module_id -> quiz role
    practice_of_kc: dict = field(default_factory=dict)  # kc_id -> practice quiz module_id
    challenge_of_kc: dict = field(default_factory=dict)  # kc_id -> challenge quiz module_id
    checkin_of_section: dict = field(default_factory=dict)  # section -> check-in module_id
    placement_of_section: dict = field(default_factory=dict)  # section -> placement module_id
    kc_of_lesson: dict = field(default_factory=dict)  # lesson module_id -> kc_id
    kc_names: dict = field(default_factory=dict)  # kc_id -> name
    kc_dimension: dict = field(default_factory=dict)  # kc_id -> dimension (grammar, ...)
    # Optional teacher-authored DAG: kc_id -> [(prerequisite_kc_id, weight), ...].
    # None preserves the legacy same-dimension, earlier-unit assumption.
    explicit_prerequisites: dict | None = None

    @property
    def prerequisite_source(self):
        return (
            PREREQUISITE_SOURCE_DAG
            if self.explicit_prerequisites is not None
            else PREREQUISITE_SOURCE_DIMENSION
        )

    def _lesson_sequence(self, kc_id):
        lesson = self.by_module.get(self.lesson_of_kc.get(kc_id))
        return lesson.sequence if lesson is not None else 10**9

    def prerequisite_entries(self, kc_id):
        """Explicit DAG prerequisites as ``[(prereq_kc_id, hop, weight), ...]``.

        Ordered by hop distance ascending (direct=1, transitive=2, ...), then
        highest edge weight/priority descending, then lesson sequence ascending,
        then ``kc_id`` ascending. When a node is reachable by multiple paths at
        the same hop, the highest incoming weight is kept; a shorter hop always
        wins over a longer one. Returns ``[]`` when no explicit DAG is loaded.
        """
        if self.explicit_prerequisites is None:
            return []
        best = {}  # prereq_kc -> (hop, best_weight)
        queue = deque([(kc_id, 0)])
        while queue:
            current, hop = queue.popleft()
            next_hop = hop + 1
            for prereq, weight in self.explicit_prerequisites.get(current, ()):
                prev = best.get(prereq)
                if prev is None:
                    best[prereq] = (next_hop, weight)
                    queue.append((prereq, next_hop))
                elif prev[0] == next_hop and weight > prev[1]:
                    best[prereq] = (next_hop, weight)
        ordered = sorted(
            best.items(),
            key=lambda item: (item[1][0], -item[1][1], self._lesson_sequence(item[0]), item[0]),
        )
        return [(prereq, hop, weight) for prereq, (hop, weight) in ordered]

    def quiz_role(self, module_id):
        """Role of a quiz (``check`` when unknown); None for other activities."""
        activity = self.by_module.get(module_id)
        if activity is None or activity.activity_type != "quiz":
            return None
        return self.role_of_quiz.get(module_id, QUIZ_CHECK)

    def is_check_quiz(self, module_id):
        return self.quiz_role(module_id) == QUIZ_CHECK

    def check_quizzes(self):
        """Check quizzes with KCs, in course order."""
        return [
            activity.module_id
            for activity in self.activities
            if activity.module_id in self.kcs_of_quiz and self.is_check_quiz(activity.module_id)
        ]

    def unit_of_kc(self, kc_id):
        """The course section of the KC's lesson, or None."""
        lesson = self.by_module.get(self.lesson_of_kc.get(kc_id))
        return lesson.section if lesson else None

    def prerequisite_kcs(self, kc_id):
        """Prerequisites of ``kc_id`` from the explicit DAG, or legacy fallback.

        When ``explicit_prerequisites`` is loaded from ``kc_prerequisites.csv``,
        returns direct then transitive prerequisites ordered by hop distance
        ascending, priority/weight descending, then lesson sequence ascending.
        Otherwise uses the course-design assumption
        (``config.PREREQUISITE_RELATION``): same dimension, earlier unit,
        nearest unit first, then course order.
        """
        if self.explicit_prerequisites is not None:
            return [prereq for prereq, _hop, _weight in self.prerequisite_entries(kc_id)]
        dimension, unit = self.kc_dimension.get(kc_id), self.unit_of_kc(kc_id)
        if not dimension or unit is None:
            return []
        earlier = [
            other
            for other, other_dimension in self.kc_dimension.items()
            if other != kc_id
            and other_dimension == dimension
            and self.unit_of_kc(other) is not None
            and self.unit_of_kc(other) < unit
        ]
        return sorted(
            earlier,
            key=lambda other: (
                -self.unit_of_kc(other),
                self.by_module[self.lesson_of_kc[other]].sequence,
            ),
        )

    def from_section_of(self, module_id):
        """Course order starting at the first activity of ``module_id``'s section.

        Wraps around, so every activity appears once. With an unknown module
        (or None) it is plain course order from the start.
        """
        anchor = self.by_module.get(module_id)
        if anchor is None:
            return list(self.activities)
        start = next(
            index
            for index, activity in enumerate(self.activities)
            if activity.section == anchor.section
        )
        return self.activities[start:] + self.activities[:start]


def _text(value):
    return "" if value is None or pd.isna(value) else str(value)


def _section(value):
    """Section number from a CSV cell: 0 where missing (None or NaN)."""
    return 0 if value is None or pd.isna(value) else int(value)


def _clean_kc_id(value, field_name):
    if value is None or pd.isna(value):
        raise ValueError(f"Missing {field_name} in prerequisite edge")
    text = str(value).strip()
    if not text:
        raise ValueError(f"Blank {field_name} in prerequisite edge")
    return text


def _clean_weight(value):
    if value is None or value is pd.NA or (isinstance(value, str) and not value.strip()):
        return 1.0
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Prerequisite weight/priority must be finite, got {value!r}")
    try:
        weight = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid prerequisite weight/priority: {value!r}") from exc
    if not math.isfinite(weight):
        raise ValueError(f"Prerequisite weight/priority must be finite, got {value!r}")
    return weight


def validate_prerequisite_dag(edges, valid_kcs=None):
    """Validate prerequisite edges and return a canonical adjacency mapping.

    Each item in ``edges`` is ``(kc_id, prerequisite_kc_id)`` or
    ``(kc_id, prerequisite_kc_id, weight)``, meaning ``prerequisite_kc_id``
    comes before ``kc_id``. Rejects blank ids, non-finite weights, self-loops,
    duplicate edges, unknown KCs (when ``valid_kcs`` is given), and directed
    cycles (via Kahn's topological sort).

    Returns ``{kc_id: [(prerequisite_kc_id, weight), ...]}`` with keys sorted
    and each prerequisite list sorted by ``(-weight, prerequisite_kc_id)``.
    """
    allowed = None if valid_kcs is None else {str(kc).strip() for kc in valid_kcs}
    seen_edges = set()
    adjacency = {}
    nodes = set()
    indegree = {}
    outdegree = {}
    dependents = {}  # prereq -> [kc]

    for edge in edges:
        if len(edge) == 2:
            raw_kc, raw_prereq = edge
            raw_weight = 1.0
        elif len(edge) == 3:
            raw_kc, raw_prereq, raw_weight = edge
        else:
            raise ValueError(
                f"Each prerequisite edge must have 2 or 3 elements, got {edge!r}"
            )
        kc_id = _clean_kc_id(raw_kc, "kc_id")
        prereq_id = _clean_kc_id(raw_prereq, "prerequisite_kc_id")
        weight = _clean_weight(raw_weight)

        if kc_id == prereq_id:
            raise ValueError(f"Self-loop prerequisite on KC {kc_id!r}")
        if allowed is not None:
            if kc_id not in allowed:
                raise ValueError(f"Unknown kc_id in prerequisites: {kc_id!r}")
            if prereq_id not in allowed:
                raise ValueError(f"Unknown prerequisite_kc_id in prerequisites: {prereq_id!r}")
        key = (kc_id, prereq_id)
        if key in seen_edges:
            raise ValueError(
                f"Duplicate prerequisite edge: ({kc_id!r}, {prereq_id!r})"
            )
        seen_edges.add(key)
        adjacency.setdefault(kc_id, []).append((prereq_id, weight))
        nodes.add(kc_id)
        nodes.add(prereq_id)
        indegree[kc_id] = indegree.get(kc_id, 0) + 1
        indegree.setdefault(prereq_id, 0)
        outdegree[prereq_id] = outdegree.get(prereq_id, 0) + 1
        outdegree.setdefault(kc_id, 0)
        dependents.setdefault(prereq_id, []).append(kc_id)

    # Kahn's topological sort (prereq -> kc), plus reverse pruning of zero
    # out-degree nodes so the error names the exact KCs caught in cycles.
    remaining = set(nodes)
    queue = deque(node for node in nodes if indegree.get(node, 0) == 0)
    while queue:
        node = queue.popleft()
        remaining.discard(node)
        for dep in dependents.get(node, ()):
            indegree[dep] -= 1
            if indegree[dep] == 0:
                queue.append(dep)
    if remaining:
        rev_queue = deque(node for node in remaining if outdegree.get(node, 0) == 0)
        while rev_queue:
            node = rev_queue.popleft()
            if node not in remaining:
                continue
            remaining.discard(node)
            for prereq, _ in adjacency.get(node, ()):
                if prereq in remaining:
                    outdegree[prereq] -= 1
                    if outdegree[prereq] == 0:
                        rev_queue.append(prereq)
        cycle_kcs = ", ".join(sorted(remaining))
        raise ValueError(f"Cycle detected in KC prerequisites involving: {cycle_kcs}")

    return {
        kc_id: sorted(adjacency[kc_id], key=lambda item: (-item[1], item[0]))
        for kc_id in sorted(adjacency)
    }


def load_kc_prerequisites(data_dir, valid_kcs=None):
    """Load and validate optional ``kc_prerequisites.csv`` from ``data_dir``.

    Returns ``None`` when the file is absent (preserving the legacy
    same-dimension, earlier-unit assumption). Uses optional numeric ``weight``
    column, falling back to ``priority`` if present, else ``1.0``.
    """
    path = Path(data_dir) / PREREQUISITES_FILE
    if not path.is_file():
        return None
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(
            f"{path} is empty; expected columns kc_id, prerequisite_kc_id"
        ) from exc
    required = {"kc_id", "prerequisite_kc_id"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"{path} is missing required columns: {', '.join(sorted(missing))}"
        )
    weight_col = (
        "weight"
        if "weight" in frame.columns
        else ("priority" if "priority" in frame.columns else None)
    )
    if weight_col is not None:
        edges = zip(frame["kc_id"], frame["prerequisite_kc_id"], frame[weight_col])
    else:
        edges = zip(frame["kc_id"], frame["prerequisite_kc_id"])
    return validate_prerequisite_dag(edges, valid_kcs=valid_kcs)


def build_course_graph(
    activity_catalog,
    kc_activity_map,
    kc_names=None,
    kc_dimension=None,
    explicit_prerequisites=None,
):
    """Turn the two collector exports into a ``CourseGraph``."""
    catalog = activity_catalog.copy()
    if "visible" in catalog.columns:
        catalog = catalog[pd.to_numeric(catalog["visible"], errors="coerce").fillna(1).gt(0)]
    tracking = (
        pd.to_numeric(catalog["completion_tracking"], errors="coerce").fillna(0)
        if "completion_tracking" in catalog.columns
        else pd.Series(0, index=catalog.index)
    )
    if tracking.gt(0).any():
        catalog = catalog[tracking.gt(0)]
    else:  # a course without completion tracking: every learning activity counts
        catalog = catalog[~catalog["activity_type"].astype(str).isin(NON_LEARNING_TYPES)]
    catalog = catalog.sort_values("sequence", kind="mergesort")

    activities = [
        Activity(
            module_id=int(row.course_module_id),
            activity_type=str(row.activity_type),
            name=_text(getattr(row, "activity_name", "")),
            topic=_text(getattr(row, "topic", "")),
            section=_section(getattr(row, "section_number", 0)),
            sequence=int(row.sequence),
        )
        for row in catalog.itertuples(index=False)
    ]
    roles = (
        {
            int(module_id): (str(role).strip() or QUIZ_CHECK)
            for module_id, role, kind in zip(
                catalog["course_module_id"],
                catalog["quiz_role"].fillna(""),
                catalog["activity_type"].astype(str),
            )
            if kind == "quiz"
        }
        if "quiz_role" in catalog.columns
        else {}
    )
    graph = CourseGraph(
        activities=activities,
        by_module={activity.module_id: activity for activity in activities},
        role_of_quiz=roles,
        kc_names={str(k): str(v) for k, v in (kc_names or {}).items()},
        kc_dimension={str(k): str(v) for k, v in (kc_dimension or {}).items() if v},
        explicit_prerequisites=explicit_prerequisites,
    )
    if kc_activity_map is None or kc_activity_map.empty:
        return graph

    links = kc_activity_map.assign(
        kc_id=kc_activity_map["kc_id"].astype(str),
        course_module_id=pd.to_numeric(kc_activity_map["course_module_id"], errors="coerce"),
    ).dropna(subset=["course_module_id"])
    links["course_module_id"] = links["course_module_id"].astype(int)
    links = links[links["course_module_id"].isin(graph.by_module)]
    links["_sequence"] = links["course_module_id"].map(
        lambda module_id: graph.by_module[module_id].sequence
    )
    questions = (
        pd.to_numeric(links["question_count"], errors="coerce").fillna(0)
        if "question_count" in links.columns
        else 0
    )
    links = links.assign(_questions=questions)

    lessons = links[links["role"].eq(ROLE_LEARN)].sort_values("_sequence", kind="mergesort")
    for row in lessons.itertuples(index=False):
        # A KC with several resources: the first in course order is its lesson.
        graph.lesson_of_kc.setdefault(row.kc_id, row.course_module_id)
        graph.kc_of_lesson.setdefault(row.course_module_id, row.kc_id)
    practice = links[links["role"].eq(ROLE_PRACTICE)].sort_values(
        ["_questions", "_sequence"], ascending=[False, True], kind="mergesort"
    )
    for row in practice.itertuples(index=False):
        role = graph.quiz_role(row.course_module_id)
        if role == QUIZ_CHECK:
            # A KC checked in several quizzes: the one with most of its questions.
            graph.quiz_of_kc.setdefault(row.kc_id, row.course_module_id)
        elif role == QUIZ_PRACTICE:
            graph.practice_of_kc.setdefault(row.kc_id, row.course_module_id)
        elif role == QUIZ_CHALLENGE:
            graph.challenge_of_kc.setdefault(row.kc_id, row.course_module_id)
    for row in practice.sort_values("kc_id", kind="mergesort").itertuples(index=False):
        kcs = graph.kcs_of_quiz.setdefault(row.course_module_id, [])
        if row.kc_id not in kcs:  # a repeated map row must not list a KC twice
            kcs.append(row.kc_id)
    for activity in graph.activities:
        if graph.quiz_role(activity.module_id) == QUIZ_CHECKIN:
            graph.checkin_of_section.setdefault(activity.section, activity.module_id)
        elif graph.quiz_role(activity.module_id) == QUIZ_PLACEMENT:
            graph.placement_of_section.setdefault(activity.section, activity.module_id)
    return graph
