# Recommender

Turns each learner's profile into a ranked **queue** of next activities. It is
rule-based on purpose: every recommendation must be explainable to the learner
in one sentence they can check against their own results. Each item carries

- a **reason code** and a sentence for the learner ("2 of 8 questions
  answered correctly"), never a raw probability;
- its **basis**: the learner's own answers (`evidence`), a model estimate
  (`prediction`), or plain course order;
- an `evidence` JSON object with the numbers, for teachers.

The rules decide *what* is worth recommending (revise a failed quiz's lessons,
review a weak KC, prepare for the next quiz, continue the course); a fixed
slot layout decides *how many of each* reach the visible top 5, so a learner
is never stuck in remediation. Precomputed **failure branches** let Moodle
react to a failed quiz at once, without waiting for the engine.

```bash
python knowledge-engine.py estimate --course <id>   # knowledge states
python learner-model.py --course <id>               # learner profiles
python recommend.py generate --course <id>          # -> courses/<site>/<id>/recommendations/
python recommend.py evaluate --course <id>          # offline replay against baselines (.venv-kt
                                                    #    when a deep model is promoted)
```

`recommend.py` in the repository root is the same as `python -m recommender`.

## Inputs

| File | From | Used for |
| --- | --- | --- |
| `weak_areas.csv` | learner model | which KCs are a concern, and on what basis |
| `learner_kc_state.csv` | learner model | answers, observed accuracy, prediction, last answer time |
| `learner_activity_state.csv` | learner model | failed and passed quizzes, lesson views and their times |
| `learner_placement.csv` | learner model | placement answers per unit (optional; layout kc) |
| `learner_profile.csv` | learner model | population, estimator stage |
| `build_manifest.json` | learner model | cutoff, mapping version, thresholds, input hashes |
| `activity_catalog.csv`, `kc_activity_map.csv` | collector | course order; KC to lesson and to practice quiz |

Learner state comes only from the learner model. Course structure is not
learner state, so it is read from the collector export; `inputs.py` checks its
SHA-256 against the hashes in `build_manifest.json` and refuses profiles built
from another export (after a course rebuild every course-module id changes).

## Rules

| Reason code | Fires when | Recommends | Basis |
| --- | --- | --- | --- |
| `revise_before_retry` | a quiz is currently failed; the lesson of one of its weak KCs was not read since the last attempt | that lesson | evidence |
| `practice_before_retry` | a check quiz is failed and a weak KC's practice quiz has not been attempted since the failed attempt | that practice quiz, right after the KC's lesson (also in the failure branch Moodle shows at once) | evidence |
| `retry_quiz` | a quiz is failed; queued right after its revise/prerequisite lessons and practice, shown once they are done | the quiz | evidence |
| `revisit_prerequisite` | a quiz was failed again although a weak KC's lesson was read between the last two attempts | up to 2 lessons of the same dimension in earlier units, weak or not assessed, nearest unit first | evidence |
| `review_weak_kc` | evidence-based concern on a KC outside a failed quiz; lesson not read since the last answer | lesson | evidence |
| `practice_weak_kc` | same, lesson read since | the KC's practice quiz (layout kc), else its check quiz | evidence |
| `refresh_after_absence` | the learner has been away at least `ABSENCE_DAYS` (7) days, measured at the list's reference time (the cutoff in the replay; else, for real learners, the time of the build, and for simulated learners the latest activity of the simulated learners in the export, so a real learner active today changes nothing for them; a per-learner refresh reuses the full run's `reference_times`, so it measures absence as the full run does) | the practice quiz (else check quiz) of the KC answered most recently, first in the list | evidence (the learner's own activity record) |
| `challenge_strong_kc` | a KC with at least 5 answers at estimated understanding 0.80 or more, its check passed, its challenge quiz never attempted, and still fresh (no activity belonging to another topic touched after that check quiz; at most 1) | the KC's challenge quiz (hard pool questions), placed right after the first onward course item (`ranking.place_challenges`), and expired in `window` / `recommendation_window.php` as soon as the learner moves on to another activity | evidence |
| `prepare_predicted_difficulty` | prediction-based concern on a KC of the quiz the learner is about to take; lesson not read | lesson | prediction |
| `take_placement` | the learner's course order reaches a unit whose placement quiz (`PLACEMENT-U<n>`) they have not attempted | that placement quiz, as the last forward item (Moodle keeps the rest of the unit closed until it is complete) | course order |
| `skip_to_check` | a KC of the unit was answered at placement level `proficient` (both placement questions right, one of them hard) and its check quiz has no attempt yet | the KC's check quiz, in place of its lesson and practice quiz | evidence (the placement answers) |
| `continue_course` | always | next open activity, from the learner's current unit | course order |
| `start_course` | the learner has done nothing yet | first activity | course order |

A failed quiz's weak KCs are those answered below the learner model's
accuracy threshold (0.60), or its single weakest KC if none is. "Current unit"
is the unit of the learner's most recent activity; the scan wraps around the
course. A lesson whose practice quiz is already passed is not offered as
"next".

**Failing again after revising.** "Failed after revising" = the latest
attempt failed and at least one weak-KC lesson of the quiz was viewed between
the previous attempt and the latest one (attempt history from
`learner_quiz_attempts.csv`, every view from `learning_events.csv`, both before
the cutoff). The revise/retry loop continues, and earlier-unit lessons are
added right after the weakest lesson (or before the retry). "Same dimension,
earlier unit = prerequisite" is a **course-design assumption**
(`config.PREREQUISITE_RELATION`), not a relation learned from data. A quiz of
Unit 1 has no earlier unit, so only the loop applies there.

**Placement (layout kc).** Every unit opens with a placement quiz
(`PLACEMENT-U<n>`): one try, deferred feedback, no pass mark, and per KC of
the unit one random pool question at difficulty 2 and one at difficulty 3
(24 questions for a 12-KC unit). Moodle restricts every other activity of the
unit until it is complete, so it is mandatory and the learner meets it only on
reaching the unit. Its answers are ordinary graded answers: the knowledge
engine counts them as evidence on the KCs they test, with no change to the
estimator. The learner model regroups them per KC (`learner_placement.csv`)
into a level: `proficient` (at least 2 answers, all right), `partial` or
`not_shown`. Course order then skips the lesson and practice quiz of every
proficient KC and offers its check directly (`skip_to_check`, with the
sentence "You answered 2 of 2 placement questions on … correctly, including a
harder one"); after the check is passed, `challenge_strong_kc` offers the
harder quiz as for anyone. Partial and not-shown KCs keep the full path, and
`continue_course` quotes their placement result. Skipping is a suggestion: the
lessons stay open in Moodle. Once the KC's check has an attempt, the check
result replaces the placement as the evidence that counts (a failed check sends
the learner back through `revise_before_retry`). The two-answer threshold is a
design choice, not a calibrated mastery estimate. In the offline replay on a
course with placement quizzes, both the rules and the baselines respect the
placement lock.

**Quiz roles (layout kc).** A KC's quiz (`quiz_of_kc`: retry, contingency,
"is the KC checked?") is always a **check** quiz; practice and challenge
quizzes are kept apart (`practice_of_kc`, `challenge_of_kc`). The upcoming
quiz of `prepare_predicted_difficulty` is the next open check quiz. A KC's
practice quiz leaves course order once its check is passed, a unit's check-in
(courses that use check-ins) once any check of that unit was attempted, and challenge quizzes appear only
through `challenge_strong_kc`. A course without roles has only check
quizzes, so every rule above works on it unchanged.

**Retry cap.** Quizzes allow unlimited attempts. After
`MAX_FAILED_CHECK_ATTEMPTS` (3) failed attempts of one check quiz in a row it
is "stuck": no `revise_before_retry` / `retry_quiz` for it and no failure
branch; its earlier-unit prerequisites are offered once
(`revisit_prerequisite` with `retry_cap_reached`), its weak KCs go to
review/practice, and the first `continue_course` item of the list carries
`stuck_quiz_module_id` / `stuck_failed_attempts` (shown to the teacher) and
says the learner may move on. Passing another check quiz afterwards releases
it for one more retry. The precomputed branch of a failure that would reach
the cap has no retry row and puts the earlier-unit lessons first, as the list
after that failure does. The manifest counts `learners_at_retry_cap`.

**Stuck early, without gain.** A check quiz also counts as stuck after
`STUCK_NO_GAIN_FAILS` (2) failures in a row when a lesson of its KCs was reread
between the last two attempts and the score did not rise
(`rules.spinning_without_gain`): rereading did not help, so retrying the same
way is unlikely to (the "wheel-spinning" pattern). The rest is the retry-cap
behaviour above; the sentence says that rereading did not raise the score.

**Which logs the rules read.** Answers and scores (every remediation rule),
lesson views (`revise_before_retry`, `review_weak_kc` vs `practice_weak_kc`,
`revisit_prerequisite`, the early stuck rule), attempt sequences (retry cap,
early stuck rule) and time away (`refresh_after_absence`). Reading time is not
used: Moodle does not record it, only the gap to the next event.

Two deliberate restrictions:

- **Predictions only prepare for the upcoming quiz.** A deep model can flag
  most of the course for one learner. Sending a Unit 1 learner to Unit 7 on
  that basis would be neither explainable nor useful.
- **A cold-start prior never produces a recommendation.** The learner model
  raises no prediction-based concern from the cold-start prior that all new
  learners share, so a new learner gets `start_course` / `continue_course`.

## Ranking

`generate` writes each learner's **full queue**: every candidate, so every
open activity of the course. Its head (rank 1..5) is the top 5 below; the
Moodle block shows the first five queue items the learner has not dealt with
yet, picked with the same slot rules (`ranking.window`, mirrored in PHP by
`recommendation_window::select`; both are tested against
`tests/fixtures/recommendation_window.json`, regenerated with
`python -m tests.window_fixture`). So the list refills as the learner works
and is empty only when the course is complete; a per-learner refresh (see
[moodle_sync/README.md](../moodle_sync/README.md)) then recomputes the queue.
`evaluate` scores the top 5 only.

**Failure branches (`group = contingency`).** After the queue come
precomputed branches, one per quiz not yet passed: "if this quiz is failed",
its KC lessons weakest first (observed accuracy, else the model estimate),
each followed by that KC's practice quiz, then the quiz again (`retry_quiz`).
For a quiz that is already failed the branch is "if it is failed again": the
weakest KC's lesson and practice, earlier-unit lessons, the other weak KCs'
lessons and practice, the retry. Each row names its quiz in `trigger_cmid`.
Moodle activates a branch as soon as the quiz is failed (completion state
"failed" with an attempt after the learner's refresh): `ranking.effective_queue`
/ `recommendation_window::effective_queue` put its rows first, as remediation,
and drop the quiz's plain row. So a failed quiz turns the list back to its
lessons at once, even when the engine is down; the next refresh replaces the
branch with a list built from the real attempt. Branch lessons count as done
when viewed after the failing attempt, the retry when the quiz is passed.

The top 5 has a fixed shape (`ranking.py`), not a global score:

1. up to 3 remediation items: failed-quiz items first, then lowest KT estimated
   understanding (falling back to observed accuracy);
2. up to 2 `prepare` lessons;
3. the next activities in course order, with a fresh challenge quiz placed
   right after the first onward activity.

One slot is always kept for a way forward, so a learner with many weak KCs is
not trapped in remediation and the list is empty only when the course has no
open activity. An activity appears once, with its most specific reason.

## Output

`recommendations.csv`, one row per learner and rank (the full queue, then the
failure branches): `learner_id, rank, group, trigger_cmid, course_module_id, activity_type, activity_name, kc_id, kc_name, reason_code,
reason_text, basis, evidence, policy, generated_at, as_of, estimator_phase,
source_population, mapping_version, recommender_version`.

`reason_text` uses counts a learner can check ("2 of 8 questions"), never a
probability, and a prediction-based text starts with "Estimate, not based on
your answers". `evidence` is a JSON object with the numbers, for teachers.
`recommendation_manifest.json` records input hashes, settings, and how many
learners have at least one evidence- or prediction-based item.

## Evaluation

`recommend.py evaluate --course <id> --cutoffs 6 --horizon-days 7` (code in `experiments/replay/evaluate.py`) replays the
pipeline at past cutoffs (knowledge states up to T-1, learner model strictly
before T) and compares `rules` with five comparison policies
(`baselines.py`). All of them skip completed activities, so they differ only
in which open activity they choose:

| Policy | Family | Recommends |
| --- | --- | --- |
| `course_order` | non-personalised | the first open activities from the top of the course |
| `popularity` | non-personalised | the open activities most learners of the same population have completed |
| `random` | non-personalised | open activities drawn at random (seeded per learner) |
| `content_based` | content-based | open activities whose KC dimension and unit are closest to what the learner got wrong (no answers: course order) |
| `item_cf` | item-based collaborative filtering | open activities that learners of the same population did together with this learner's activities (nothing done: popularity) |
| `rules` | knowledge-based, explainable | the recommender above |

It writes `metrics.csv` (per cutoff), `summary.csv`, `learner_metrics.csv`
(per learner, cutoff and policy), `policy_differences.csv` (`rules` minus each
baseline with 95 % learner-bootstrap intervals) and `report.md`.

| Metric | Shows | Caveat |
| --- | --- | --- |
| `hit_at_n`, `mrr`, `first_next_hit` | agreement with what learners did next | simulated learners revise after failing and move forward in order; rules built on the same habits agree by construction |
| `precision_at_n`, `recall_at_n`, `ndcg_at_n` | the same agreement as standard top-N ranking metrics | same caveat |
| later accuracy on flagged vs other KCs | whether flagged KCs really were weak | flagged KCs are selected for low past accuracy; part of the gap is KC difficulty |
| `weak_kc_coverage_at_n` (also by basis) | share of a learner's weak KCs whose lesson or practice activity is in the top N (report §2.7); a course without practice quizzes uses the check quiz | the rules use the same screening: shows they act on it, not that it is right |
| `policy_differences.csv` | `rules` minus each baseline on hit, reciprocal rank, NDCG and coverage per (cutoff, learner), learners resampled | covers learner sampling noise in this data only |
| shares by basis | how much is personalised | most rows are course order while most learner x KC states are cold start |
| `stability_jaccard` | overlap of a learner's list between cutoffs | |

Leakage controls: the `bkt` variant has no trained weights and is scored on
every learner; the `active` variant (a promoted deep model, trained on the
whole period) is scored only on its held-out test learners.

Results on simulated learners describe the simulator, not real learners.

## Limits

- Rules, thresholds and slot sizes are design choices, not calibrated.
- The prerequisite relation (same dimension, earlier unit) is an assumption
  about the course design, not learned from data. Weak KCs of a failed quiz are judged on all
  answers to that KC so far, not on the last attempt alone.
- Nobody followed these recommendations: the replay measures agreement and
  targeting, not learning gain. Any effect of lessons on simulated answers is
  a generator assumption (`--lesson-gain`).
- Time away is used only by `refresh_after_absence`, with a fixed threshold.
  Real learners (EdNet-KT3) answer a KC less accurately the longer the gap
  since their last answer on it (experiments/context_rules/absence.py); that
  is an association, and 7 days is a design choice, not a fitted value.

## Files

| File | Role |
| --- | --- |
| `config.py` | paths and the tunable numbers |
| `schemas.py` | output columns, reason codes, validation |
| `inputs.py` | loads and cross-checks one snapshot |
| `course.py` | ordered activities and KC links |
| `rules.py` | one rule per reason code, producing candidates |
| `ranking.py` | slots, order, de-duplication |
| `reasons.py` | learner-facing sentences |
| `baselines.py` | comparison policies |
| `generate.py` | orchestration, CSV and manifest |
| `experiments/replay/evaluate.py` | offline replay and metrics (outside the package: nothing in it runs when Moodle asks for a list) |
