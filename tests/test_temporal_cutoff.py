"""learner_model.temporal: per-learner cutoffs match text learner ids."""

import pandas as pd

from learner_model.temporal import truncate_frames


def test_a_per_learner_cutoff_keeps_rows_of_text_learner_ids():
    events = pd.DataFrame({"learner_id": pd.Series(["42", "43"], dtype="string"),
                           "timestamp_unix": [100, 100]})
    empty = pd.DataFrame({"learner_id": pd.Series([], dtype="string"), "timestamp_unix": []})
    kept, *_ = truncate_frames(events, empty, empty, {42: 200})
    assert kept["learner_id"].tolist() == ["42"]
