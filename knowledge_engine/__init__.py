"""Knowledge estimation for Moodle learners.

Turns a course's own graded answers into learner-by-KC knowledge states, in
three estimator stages:

    cold start  per-KC Bayesian Knowledge Tracing with fixed parameters
    trained     once enough answers exist, BKT is fitted per KC and a deep KT
                model is trained; fitted BKT is used
    promoted    the deep model is used, but only after it has beaten fitted
                BKT and a logistic baseline on held-out learners of the course

No benchmark dataset is read here. The benchmark experiment in
``experiments/kt_benchmark/`` justifies the choice of model; it never supplies
weights, KC identities or learner states to this package.
"""
