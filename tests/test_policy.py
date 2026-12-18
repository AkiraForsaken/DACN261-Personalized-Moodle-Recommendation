"""Parity tests for shared policy thresholds across packages."""

from course_workspace import policy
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
