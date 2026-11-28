"""Sending test's predictions to the workshop's scoring service, which scores them with the task's metric against the
hidden answers, puts the run on the task's leaderboard and answers with its score."""

import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any

import lorentz_toolkit
from lorentz_toolkit.runs import leiden_time
from lorentz_toolkit.tasks import TASKS, Score

logger = logging.getLogger(__name__)

SPACE_URL = "https://glsch-lorentz-workshop-leaderboard.hf.space"

# What the service answers while it starts after sleeping; tried again this many times.
STARTING = (502, 503, 504)
RETRIES = 4


class SubmissionError(Exception):
    """The scoring service refused the submission, or couldn't be reached: `problems` says why, `status` is the HTTP
    status when there is one."""

    def __init__(self, problems: list[str], status: int | None = None) -> None:
        super().__init__("\n".join(problems))
        self.problems = problems
        self.status = status


def submit(
    predictions: Mapping[str, Any],
    team: str,
    task: str,
    description: str = "",
    url: str = SPACE_URL,
    timeout: float = 300,
    wait: float = 30,
) -> dict[str, Any]:
    """Sends test's predictions as the team's run on the task, with an optional description of the run, and gives
    the service's answer: `task`, `team`, `run` (the run's name), `description`, `time`, and `score` (`value`,
    `higher_is_better` and the diagnostics participants see).

    A service that is starting is tried again `RETRIES` times, `wait` seconds apart. Raises `SubmissionError` when
    the submission is refused (its problems as the service gives them) or the service can't be reached.
    """
    body = {
        "task": task,
        "team": team,
        "description": description,
        "predictions": predictions,
        "toolkit": lorentz_toolkit.__version__,
    }
    request = urllib.request.Request(
        url.rstrip("/") + "/api/submit",
        data=json.dumps(body, default=_plain).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": f"dh--lorentz--toolkit/{body['toolkit']}"},
        method="POST",
    )
    for attempt in range(RETRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in STARTING:
                raise SubmissionError(_problems(error), error.code) from None
            state = f"it answers {error.code}"
        except urllib.error.URLError as error:
            if not isinstance(error.reason, ConnectionRefusedError):
                raise SubmissionError([f"The scoring service at {url} can't be reached: {error.reason}."]) from None
            state = "it refuses connections"
        except TimeoutError:
            raise SubmissionError(
                [
                    f"The scoring service didn't answer within {timeout:g} s. Look for the run on the leaderboard "
                    "before sending it again."
                ]
            ) from None
        if attempt < RETRIES:
            logger.warning("The scoring service is starting; trying again in %g s.", wait)
            time.sleep(wait)
    raise SubmissionError(
        [f"The scoring service at {url} is still starting ({state}) after {RETRIES + 1} tries; try again later."]
    )


def submission_summary(answer: Mapping[str, Any]) -> str:
    """The service's answer for people: the team, the run's name, time and description, its score and the
    diagnostics participants see."""
    lines = [f"Team {answer['team']}, run {answer['run']}, {leiden_time(answer['time'])}"]
    if answer.get("description"):
        lines.append(f"Description: {answer['description']}")
    score = answer["score"]
    lines.append(_score_summary(answer["task"], Score(score["value"], score["higher_is_better"], score["diagnostics"])))
    return "\n".join(lines)


def _score_summary(task: str, score: Score) -> str:
    """The task's own summary of the score; its value and diagnostics as they come for a task this version of the
    toolkit doesn't know, or doesn't know as the service scores it."""
    if task in TASKS:
        try:
            return TASKS[task].summary(score)
        except KeyError:
            pass
    better = "higher" if score.higher_is_better else "lower"
    return "\n".join(
        [f"Score: {score.value:.4f} ({better} is better)"]
        + [f"{name}: {value}" for name, value in score.diagnostics.items()]
    )


def _problems(error: urllib.error.HTTPError) -> list[str]:
    """The problems a refusal gives, or its status when it gives none."""
    try:
        problems = json.loads(error.read())["problems"]
    except (ValueError, KeyError, TypeError):
        problems = None
    if isinstance(problems, list) and problems:
        return [str(problem) for problem in problems]
    return [f"The scoring service refused the submission: {error.code} {error.reason}."]


def _plain(value: Any) -> Any:
    """Numbers and arrays of libraries such as NumPy, as plain numbers and lists for JSON."""
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
