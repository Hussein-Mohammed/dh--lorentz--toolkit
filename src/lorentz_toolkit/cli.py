"""The dh--lorentz--toolkit command line: validate a task's folder, score predictions, run a baseline, submit test's
predictions to the leaderboard."""

import argparse
import json
import logging
import sys
from pathlib import Path

import lorentz_toolkit
from lorentz_toolkit.submit import SPACE_URL, SubmissionError, submission_summary, submit
from lorentz_toolkit.tasks import SPLITS, TASKS
from lorentz_toolkit.validate import record_name, validate


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dh--lorentz--toolkit", description=lorentz_toolkit.__doc__)
    p.add_argument("--version", action="version", version=lorentz_toolkit.__version__)
    commands = p.add_subparsers(dest="command", required=True)

    check = commands.add_parser("validate", help="check a task's folder against the shared format")
    check.add_argument("task", choices=sorted(TASKS))
    check.add_argument("folder", type=Path, help="the task's folder")
    check.add_argument("--answers", type=Path, help="the test answers, to check them too")

    score = commands.add_parser("evaluate", help="score predictions with the task's metric")
    score.add_argument("task", choices=sorted(TASKS))
    score.add_argument("predictions", type=Path, help="a JSON file in the submission format")
    score.add_argument("--folder", type=Path, required=True, help="the task's folder")
    answers = score.add_mutually_exclusive_group()
    # No default here: argparse wouldn't see a conflict between `--split dev` and `--answers`.
    answers.add_argument("--split", choices=("train", "dev"), help="the split scored (default: dev)")
    answers.add_argument("--answers", type=Path, help="the test answers, to score test's predictions")
    score.add_argument("--json", type=Path, help="write the score and all its diagnostics to this file")

    baseline = commands.add_parser("baseline", help="predict every page of a split with a baseline")
    baseline.add_argument("task", choices=sorted(TASKS))
    baseline.add_argument("folder", type=Path, help="the task's folder")
    baseline.add_argument("--split", choices=SPLITS, required=True)
    baseline.add_argument("--method", required=True, help="the baseline's name, one of the task's")
    baseline.add_argument("--output", type=Path, required=True, help="the predictions' JSON file")

    send = commands.add_parser("submit", help="send test's predictions to the leaderboard, and show their score")
    send.add_argument("task", choices=sorted(TASKS))
    send.add_argument("predictions", type=Path, help="a JSON file in the submission format, for test's pages")
    send.add_argument("--team", required=True, help="the team's name, as the leaderboard shows it")
    send.add_argument("--description", default="", help="what the run is, in up to 200 characters")
    send.add_argument("--url", default=SPACE_URL, help="the scoring service (default: %(default)s)")
    return p


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    commands = {"validate": _validate, "evaluate": _evaluate, "baseline": _baseline, "submit": _submit}
    return commands[arguments.command](arguments)


def _validate(arguments: argparse.Namespace) -> int:
    problems = validate(arguments.task, arguments.folder, arguments.answers)
    for problem in problems:
        print(problem)
    if problems:
        return 1
    print("valid")
    return 0


def _evaluate(arguments: argparse.Namespace) -> int:
    task = TASKS[arguments.task]
    predictions = json.loads(arguments.predictions.read_text(encoding="utf-8"))
    split = "test" if arguments.answers else arguments.split or "dev"
    answers = task.answers(arguments.folder, split, answers_file=arguments.answers)
    problems = task.check_submission(predictions, answers)
    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        return 1
    score = task.evaluate(predictions, answers)
    print(task.summary(score))
    if arguments.json:
        arguments.json.parent.mkdir(parents=True, exist_ok=True)
        arguments.json.write_text(json.dumps(score.to_dict(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


def _baseline(arguments: argparse.Namespace) -> int:
    task = TASKS[arguments.task]
    baselines = task.baselines(arguments.folder)
    if arguments.method not in baselines:
        names = ", ".join(baselines)
        print(f"The task {task.NAME} has no baseline {arguments.method!r}; its baselines: {names}.", file=sys.stderr)
        return 2
    predictions = task.predict(task.load(arguments.folder, arguments.split), baselines[arguments.method])
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(predictions) + "\n", encoding="utf-8")
    print(f"{len(predictions)} {record_name(task, arguments.split)}s' predictions written to {arguments.output}")
    return 0


def _submit(arguments: argparse.Namespace) -> int:
    predictions = json.loads(arguments.predictions.read_text(encoding="utf-8"))
    try:
        answer = submit(predictions, arguments.team, arguments.task, arguments.description, url=arguments.url)
    except SubmissionError as error:
        for problem in error.problems:
            print(problem, file=sys.stderr)
        return 1
    print(submission_summary(answer))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
