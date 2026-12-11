"""Paths and tunable settings of the recommender.

Every number below is a design choice. None is calibrated on learner data, and
the thesis must not present them as empirically optimised.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Inputs and outputs live in the course workspace (see course_workspace):
# course structure from the collector export (data/), learner state from the
# learner-model build made from that same export (learner_model/), output in
# recommendations/ and evaluation/.

RECOMMENDATIONS_FILE = "recommendations.csv"
MANIFEST_FILE = "recommendation_manifest.json"

# Bump when rules, ranking or reason texts change; stored on every row.
RECOMMENDER_VERSION = "1.6.0"

# --- list shape --------------------------------------------------------------
TOP_N = 5  # recommendations per learner
# At most this many remediation items (revise / retry / review / practise), so
# a struggling learner always keeps at least one way forward in the list.
MAX_REMEDIATION = 3
# At most this many lessons recommended on a model prediction alone.
MAX_PREPARE = 2

# --- thresholds --------------------------------------------------------------
# A KC of a failed quiz counts as weak below this observed accuracy. Loaded
# from build_manifest.json (low_observed_accuracy_threshold) when present,
# matching the 0.60 cutoff used by the learner model's weak-area screen; this
# is the fallback.
LOW_OBSERVED_ACCURACY = 0.60

# --- failing a quiz ------------------------------------------------------------
# Course-design assumption, not learned from data: a KC's prerequisites are the
# KCs of the same dimension taught in earlier units. Used only after a learner
# revised a quiz's lessons and failed it again (``revisit_prerequisite``).
PREREQUISITE_RELATION = "same_dimension_earlier_unit"
# At most this many earlier-unit lessons per failed quiz.
MAX_PREREQUISITES = 2
# Quizzes allow unlimited attempts. After this many failed attempts of the
# same check quiz in a row, the recommender stops sending the learner back to
# it (no revise/retry), offers the earlier-unit lessons once and lets the
# learner move on; the teacher sees the quiz as "stuck" in the evidence. The
# quiz is offered again once the learner passes another check quiz.
MAX_FAILED_CHECK_ATTEMPTS = 3
# Earlier "stuck" signal (wheel-spinning): a
# check failed this many times in a row, with a KC lesson reread in between and
# no gain in score, counts as stuck before the cap. Design choice, not fitted.
STUCK_NO_GAIN_FAILS = 2

# --- coming back after a break ------------------------------------------------
# A learner away for at least this many days first gets one short practice of
# the KC they last studied (refresh_after_absence). BKT does not model
# forgetting; this is the rule-level stand-in. Design choice, checked against
# real learners in experiments/context_rules/absence.py.
ABSENCE_DAYS = 7

# --- challenge (layout kc: one challenge quiz per KC) ----------------------------
# A KC counts as strong enough for harder practice with at least this many
# answers at this KT estimated understanding (predicted_correctness, falling
# back to observed_accuracy), and its check quiz passed. The threshold matches
# HIGH_PREDICTED_CORRECTNESS (the learner model's "strong" level).
CHALLENGE_MIN_ANSWERS = 5
CHALLENGE_MIN_ACCURACY = 0.80
# At most this many challenge items per list; placed right after the first
# onward course activity (ranking.place_challenges) and expired once another
# topic is touched.
MAX_CHALLENGE = 1

# --- unit placement (layout kc) -------------------------------------------------
# Placement levels come from the learner model (learner_placement.csv): a KC
# with every placement answer right (two: one medium, one hard) is
# "proficient". Its lesson and practice quiz leave course order and its check
# quiz is recommended directly (skip_to_check). Design choice, not calibrated.
PLACEMENT_SKIP_LEVEL = "proficient"
