"""Does a long break lower accuracy on a skill? Evidence for ``refresh_after_absence``.

    .venv-kt/bin/python -m experiments.context_rules.absence --site ednet --course 2001

For every answer on a KC that is not the learner's first on that KC, the gap
since the learner's previous answer on the **same KC** is measured, and
answers are grouped by that gap (under 1 hour, 1 hour to 1 day, 1 to 7 days,
7 to 30 days, over 30 days). If people forget, accuracy falls as the gap
grows, and the rule's threshold (``recommender.config.ABSENCE_DAYS``) should
sit where the drop becomes visible.

Two numbers per group:
  accuracy           share of correct answers;
  vs_own_mean        mean of (answer - the learner's overall accuracy), which
                     removes differences in ability between the learners who
                     take long breaks and those who do not.
95 % intervals: bootstrap over learners (1,000 resamples). The comparison is
observational: learners who come back after a month differ in other ways too
(motivation, what they did elsewhere), so this shows an association, not that
the break causes the drop. On simulated learners it describes the simulator's
built-in forgetting (half-life about 30 days).

Answers submitted together (one multi-question bundle, gap 0 s) fall into the
first group although they are not a return to the KC. ``same_time`` in the JSON
reports how many there are and the first group without them, so the size of
that mixing is visible; the five groups themselves keep every revisit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from course_workspace import CourseWorkspace

BINS = [0, 3_600, 86_400, 7 * 86_400, 30 * 86_400, np.inf]
LABELS = ["< 1 hour", "1 hour - 1 day", "1 - 7 days", "7 - 30 days", "> 30 days"]


def revisits(answers: pd.DataFrame) -> pd.DataFrame:
    """Answers that revisit a KC, with the gap since the learner's previous answer on it."""
    frame = answers.sort_values(["learner_id", "timestamp", "event_index"], kind="mergesort").copy()
    frame["own_mean"] = frame.groupby("learner_id")["correct"].transform("mean")
    frame["previous"] = frame.groupby(["learner_id", "kc_id"])["timestamp"].shift()
    frame = frame.dropna(subset=["previous"])
    frame["gap_seconds"] = frame["timestamp"] - frame["previous"]
    frame["gap"] = pd.cut(frame["gap_seconds"], BINS, labels=LABELS, right=False)
    frame["vs_own_mean"] = frame["correct"] - frame["own_mean"]
    return frame


def summarise(frame: pd.DataFrame, reps=1000, seed=20261201) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for label in LABELS:
        part = frame[frame["gap"] == label]
        if part.empty:
            rows.append({"gap": label, "answers": 0, "learners": 0})
            continue
        per = part.groupby("learner_id").agg(
            n=("correct", "size"), c=("correct", "sum"), d=("vs_own_mean", "sum")
        )
        n, c, d = per["n"].to_numpy(), per["c"].to_numpy(), per["d"].to_numpy()
        draws = rng.integers(0, len(n), size=(reps, len(n)))
        acc = c[draws].sum(1) / n[draws].sum(1)
        diff = d[draws].sum(1) / n[draws].sum(1)
        rows.append({
            "gap": label,
            "answers": int(n.sum()),
            "learners": int(len(n)),
            "accuracy": round(c.sum() / n.sum(), 4),
            "accuracy_ci_95": [round(float(np.percentile(acc, q)), 4) for q in (2.5, 97.5)],
            "vs_own_mean": round(d.sum() / n.sum(), 4),
            "vs_own_mean_ci_95": [round(float(np.percentile(diff, q)), 4) for q in (2.5, 97.5)],
        })
    return pd.DataFrame(rows)


def same_time(frame: pd.DataFrame, reps=1000, seed=20261201) -> dict:
    """The gap-0 answers inside the first group, and that group without them."""
    first = frame[frame["gap"] == LABELS[0]]
    zero = first["gap_seconds"].eq(0)
    without = summarise(frame[~(frame["gap"].eq(LABELS[0]) & frame["gap_seconds"].eq(0))],
                        reps=reps, seed=seed)
    return {
        "group": LABELS[0],
        "answers_in_group": int(len(first)),
        "same_time_answers": int(zero.sum()),
        "same_time_share": round(float(zero.mean()), 4) if len(first) else None,
        "same_time_vs_own_mean": round(float(first.loc[zero, "vs_own_mean"].mean()), 4)
        if zero.any() else None,
        "group_without_same_time": without.iloc[0].to_dict(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site", default="local")
    parser.add_argument("--course", required=True)
    parser.add_argument("--population", choices=["all", "real", "simulated"], default="all")
    args = parser.parse_args(argv)
    workspace = CourseWorkspace.of(args.course, args.site)
    answers = pd.read_csv(workspace.data / "question_answer_events.csv",
                          dtype={"learner_id": str, "kc_id": str})
    roster = pd.read_csv(workspace.data / "learner_roster.csv", dtype={"learner_id": str})
    if args.population != "all":
        flag = 1 if args.population == "simulated" else 0
        keep = set(roster.loc[roster["is_simulated"].eq(flag), "learner_id"])
        answers = answers[answers["learner_id"].isin(keep)]
    answers = answers[answers["event_type"].eq("answer")] if "event_type" in answers else answers
    frame = revisits(answers)
    table = summarise(frame)
    mixing = same_time(frame)
    out = workspace.evaluation / "absence"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"absence_{args.population}.csv", index=False)
    (out / f"absence_{args.population}.json").write_text(json.dumps({
        "data_dir": str(workspace.data), "population": args.population,
        "learners": int(answers["learner_id"].nunique()), "answers": int(len(answers)),
        "rows": table.to_dict(orient="records"),
        "same_time": mixing,
    }, indent=2, default=str) + "\n")
    print(table.to_string(index=False))
    print(json.dumps(mixing, indent=2, default=str))


if __name__ == "__main__":
    main()
