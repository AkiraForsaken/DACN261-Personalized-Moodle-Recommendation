# Experiments

Everything that evaluates the system offline. The system itself (what Moodle
uses) is in the other top-level packages: `collector`, `knowledge_engine`,
`learner_model`, `recommender`, `moodle_sync`, `api`, and the deep-KT library
`knowledge_tracing`.

Each experiment is a notebook that runs the same commands a person would type
and keeps its outputs: the executed notebook, with every table and chart, is
the record of the experiment. Running it also writes the aggregate tables to
the experiment's `results/` folder, a local copy that is not in git.
Raw data and course workspaces are not in the repository (`data/`, `courses/`).

| Experiment | Question | Data | Notebook |
| --- | --- | --- | --- |
| **Real learners** | Do the recommendations reach real learners' weak skills, were the flagged skills really weak, and how do they compare with five simpler recommenders? Which knowledge model does the promotion gate choose? Do learners answer worse after a break? | EdNet-KT3, 1,000 real learners | [`ednet_kt3/ednet_kt3_evaluation.ipynb`](ednet_kt3/ednet_kt3_evaluation.ipynb) |
| **Reference course** | The whole system on a Moodle course where every rule can fire: gate and replay | the reference English course, 300 simulated learners | [`reference_course/reference_course_evaluation.ipynb`](reference_course/reference_course_evaluation.ipynb) |
| **Knowledge-tracing benchmark** | Which knowledge-tracing model predicts best, and how many learners does a deep model need? Is the comparison fair? | EdNet-KT1 cohorts of 300–20,000 real learners; a synthetic English log | [`kt_benchmark/notebooks/`](kt_benchmark/notebooks/) 10–16 |

## Code

| Folder | Content |
| --- | --- |
| `replay/` | the offline replay (`recommend.py evaluate`): rebuilds the system at past cutoffs, runs every policy, computes the metrics and the 95 % intervals |
| `ednet_kt3/` | converts EdNet-KT3 into the files of a Moodle course export (`python -m experiments.ednet_kt3 convert`) |
| `context_rules/` | accuracy by time since the last answer on a skill (`absence.py`) |
| `course_gate/` | oracle AUC on a simulated course: the best any model could reach on the simulator's own answers |
| `kt_benchmark/` | the benchmark pipeline (`run_benchmark.sh`, `hardening.py`, `fairness.py`) and its notebooks; see its [README](kt_benchmark/README.md) |
| `results.py` | helpers the notebooks share (run a command, export aggregate results) |

## The replay, in short

At six past moments (cutoffs) the system is rebuilt from what had happened
before that moment; each policy (ours = `rules`, plus `rules_without_context`
and five simpler recommenders) picks five activities per learner, and the
lists are compared with the following seven days:

1. **Were the flagged skills really weak?** Later accuracy on the skills the
   rules flagged, against the learner's other skills.
2. **Did the list reach the learner's weak skills?** Weak-skill coverage@5.
3. **Did the list match what the learner did next?** hit@5, MRR, NDCG@5:
   agreement with past behaviour, not benefit.

"Rules minus each other policy" comes with a 95 % interval from a bootstrap
over learners. No learner followed these recommendations, so no result here
measures learning gain.
