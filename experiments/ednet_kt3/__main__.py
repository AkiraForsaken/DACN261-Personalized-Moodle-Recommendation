"""python -m experiments.ednet_kt3 convert --learners 1000 [--course 2001] [--site ednet]

Writes an offline course workspace (``courses/<site>/<course>/data``) from a
public log of real learners. Then run the course pipeline on it as usual:

    .venv-kt/bin/python knowledge-engine.py estimate --site ednet --course 2001
    .venv-kt/bin/python learner-model.py --site ednet --course 2001
    .venv-kt/bin/python recommend.py evaluate --site ednet --course 2001
"""

import argparse
from pathlib import Path

from course_workspace import CourseWorkspace

from . import ednet_kt3

DEFAULT_SITE = "ednet"
DEFAULT_COURSE = 2001


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m experiments.ednet_kt3", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    kt3 = sub.add_parser("convert", help="EdNet-KT3 -> offline course workspace")
    kt3.add_argument("--kt3-zip", type=Path, default=ednet_kt3.DEFAULT_DIR / "EdNet-KT3.zip")
    kt3.add_argument("--contents-dir", type=Path,
                     default=ednet_kt3.DEFAULT_DIR / "contents",
                     help="folder with questions.csv and lectures.csv")
    kt3.add_argument("--learners", type=int, default=1000)
    kt3.add_argument("--seed", type=int, default=ednet_kt3.DEFAULT_SEED)
    kt3.add_argument("--min-answers", type=int, default=50)
    kt3.add_argument("--min-span-days", type=float, default=7.0)
    kt3.add_argument("--quiz-role", choices=ednet_kt3.QUIZ_ROLES, default="practice",
                     help="role of each KC's quiz (see the module docstring; default practice)")
    kt3.add_argument("--site", default=DEFAULT_SITE)
    kt3.add_argument("--course", type=int, default=DEFAULT_COURSE)
    args = parser.parse_args(argv)

    if args.site == "local":
        parser.error("site 'local' holds Moodle courses; use an offline site such as 'ednet'")
    workspace = CourseWorkspace.of(args.course, args.site)
    manifest = ednet_kt3.convert(
        args.kt3_zip, args.contents_dir, workspace.data, args.course, args.learners,
        seed=args.seed, min_answers=args.min_answers, min_span_days=args.min_span_days,
        quiz_role=args.quiz_role,
    )
    workspace.write_course_info(
        fullname=manifest["course_fullname"], shortname=manifest["course_shortname"],
        built_by="experiments.ednet_kt3", source=manifest["source"], offline_only=True,
    )
    print(f"Wrote {workspace.data}: {manifest['counts']}")


if __name__ == "__main__":
    main()
