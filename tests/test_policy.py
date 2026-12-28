"""Parity and validation tests for shared policy thresholds across packages."""

from dataclasses import FrozenInstanceError

import pytest

from course_workspace import policy
from course_workspace.policy import DEFAULT_POLICY, PolicyConfig
from learner_model import config as learner_config
from recommender import config as recommender_config


def test_shared_policy_thresholds_match_canonical_source():
    assert learner_config.LOW_PREDICTED_CORRECTNESS == policy.LOW_PREDICTED_CORRECTNESS
    assert learner_config.HIGH_PREDICTED_CORRECTNESS == policy.HIGH_PREDICTED_CORRECTNESS
    assert learner_config.LOW_OBSERVED_ACCURACY == policy.LOW_OBSERVED_ACCURACY
    assert learner_config.STRONG_OBSERVED_ACCURACY == policy.STRONG_OBSERVED_ACCURACY
    assert (
        learner_config.MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN
        == policy.MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN
    )

    assert recommender_config.LOW_OBSERVED_ACCURACY == policy.LOW_OBSERVED_ACCURACY
    assert recommender_config.TOP_N == policy.TOP_N
    assert recommender_config.MAX_REMEDIATION == policy.MAX_REMEDIATION
    assert recommender_config.MAX_PREPARE == policy.MAX_PREPARE
    assert recommender_config.CHALLENGE_MIN_ANSWERS == policy.CHALLENGE_MIN_ANSWERS
    assert recommender_config.CHALLENGE_MIN_ACCURACY == policy.CHALLENGE_MIN_ACCURACY


def test_default_policy_dataclass_is_frozen_and_matches_constants():
    assert isinstance(DEFAULT_POLICY, PolicyConfig)
    assert DEFAULT_POLICY.low_predicted_correctness == policy.LOW_PREDICTED_CORRECTNESS
    assert DEFAULT_POLICY.high_predicted_correctness == policy.HIGH_PREDICTED_CORRECTNESS
    assert DEFAULT_POLICY.low_observed_accuracy == policy.LOW_OBSERVED_ACCURACY
    assert DEFAULT_POLICY.strong_observed_accuracy == policy.STRONG_OBSERVED_ACCURACY
    assert (
        DEFAULT_POLICY.min_attempts_for_evidence_concern
        == policy.MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN
    )
    assert DEFAULT_POLICY.top_n == policy.TOP_N
    assert DEFAULT_POLICY.max_remediation == policy.MAX_REMEDIATION
    assert DEFAULT_POLICY.max_prepare == policy.MAX_PREPARE
    assert DEFAULT_POLICY.challenge_min_answers == policy.CHALLENGE_MIN_ANSWERS
    assert DEFAULT_POLICY.challenge_min_accuracy == policy.CHALLENGE_MIN_ACCURACY

    with pytest.raises(FrozenInstanceError):
        DEFAULT_POLICY.top_n = 10


def test_policy_config_accepts_valid_boundary_values():
    custom = PolicyConfig(
        low_predicted_correctness=0.5,
        high_predicted_correctness=1.0,
        low_observed_accuracy=0.4,
        strong_observed_accuracy=1.0,
        min_attempts_for_evidence_concern=1,
        top_n=4,
        max_remediation=4,
        max_prepare=0,
        challenge_min_answers=1,
        challenge_min_accuracy=1.0,
    )
    assert custom.max_remediation + custom.max_prepare == custom.top_n


@pytest.mark.parametrize(
    "overrides",
    [
        {"low_predicted_correctness": 0.0},
        {"low_predicted_correctness": 0.8},
        {"high_predicted_correctness": 1.1},
        {"low_observed_accuracy": -0.1},
        {"low_observed_accuracy": 0.8},
        {"strong_observed_accuracy": 1.01},
        {"min_attempts_for_evidence_concern": 0},
        {"top_n": 0},
        {"max_remediation": -1},
        {"max_prepare": -1},
        {"max_remediation": 4, "max_prepare": 2, "top_n": 5},
        {"challenge_min_answers": 0},
        {"challenge_min_accuracy": 0.0},
        {"challenge_min_accuracy": 1.2},
        {"low_predicted_correctness": float("nan")},
    ],
)
def test_policy_config_rejects_invalid_values(overrides):
    with pytest.raises(ValueError):
        PolicyConfig(**overrides)
