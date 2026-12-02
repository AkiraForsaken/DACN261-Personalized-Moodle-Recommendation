"""Real-learner data for the offline replay.

Converts a public log of real learners into the course workspace contract
(``courses/<site>/<id>/data/``) so that the unchanged course pipeline
(knowledge engine -> learner model -> recommender -> ``recommend.py evaluate``)
can be replayed on real learners instead of simulated ones.

Such a workspace is **offline only**: its learners are not Moodle users, its
collection manifest says ``offline_only``, and the Moodle bundle refuses it.
It is kept apart from any Moodle course: separate data, used for the replay only.
"""
