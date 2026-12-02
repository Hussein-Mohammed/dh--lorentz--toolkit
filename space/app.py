"""The workshop's scoring service: test's predictions checked and scored with the toolkit's own metric against the
hidden answers, kept, and ranked on each of their task's leaderboards.

Settings from the environment: `DATASET` (the private dataset mirroring the store; empty, the store stays local),
`HF_TOKEN` (the dataset's token), `DATA_DIR` (the store's folder), `CLOSES` (when submissions close, an ISO time),
`TOOLKIT_COMMIT` (the toolkit's commit, which `/health` gives). Run with `uvicorn app:create_app --factory`.
"""

import json
import logging
import os
import random
import threading
import time
import unicodedata
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

import lorentz_toolkit
import page
from lorentz_toolkit.runs import run_name
from lorentz_toolkit.submit import submission_summary
from lorentz_toolkit.tasks import TASKS, Leaderboard
from store import Store

logger = logging.getLogger(__name__)

CLOSES = "2026-12-11T23:59:00+01:00"
MAX_BODY = 10 * 1024 * 1024
TEAM_LENGTH = (2, 40)
MAX_DESCRIPTION = 200
SHOWN_PROBLEMS = 20  # a refusal lists this many of a submission's problems at most
UPLOAD_INTERVAL = 60  # seconds between tries of the uploads waiting, when no new run wakes the uploader
UPLOAD_AT_STOP = 60  # seconds the service waits, when it stops, for the runs waiting to be uploaded
TOO_LARGE = f"The submission is over {MAX_BODY // 2**20} MB."


@dataclass(frozen=True)
class Settings:
    dataset: str = ""
    token: str | None = None
    data_dir: str = "/tmp/lorentz"
    closes: datetime | None = datetime.fromisoformat(CLOSES)
    commit: str = ""

    @classmethod
    def from_environment(cls) -> "Settings":
        closes = os.environ.get("CLOSES", CLOSES)
        return cls(
            dataset=os.environ.get("DATASET", ""),
            token=os.environ.get("HF_TOKEN") or None,
            data_dir=os.environ.get("DATA_DIR", "/tmp/lorentz"),
            closes=datetime.fromisoformat(closes) if closes else None,
            commit=os.environ.get("TOOLKIT_COMMIT", ""),
        )


class Refusal(Exception):
    """A submission refused: the HTTP status, and its problems as sentences."""

    def __init__(self, status: int, problems: list[str]) -> None:
        super().__init__(" ".join(problems))
        self.status = status
        self.problems = problems


class Service:
    """The tasks' answers and leaderboards, over the store."""

    def __init__(
        self,
        store: Store,
        closes: datetime | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        generator: random.Random | None = None,
    ) -> None:
        self.store = store
        self.closes = closes
        self.now = now
        self.generator = generator or random.Random()
        self.lock = threading.Lock()  # naming a run and saving it
        self.answers = {
            task: TASKS[task].answers(None, "test", answers_file=store.answers_file(task)) for task in store.tasks()
        }
        self.runs: dict[str, list[dict[str, Any]]] = {task: [] for task in self.answers}
        self.teams: dict[str, str] = {}  # a team's name, compared, to its name as first written
        stored = [run for task in self.answers for run in store.runs(task)]
        for run in sorted(stored, key=lambda run: datetime.fromisoformat(run["time"])):
            self._add(run)
        logger.info("Tasks %s, with %d runs.", ", ".join(self.answers) or "none", len(stored))

    def is_open(self) -> bool:
        return self.closes is None or self.now() < self.closes

    def submit(self, body: Any, toolkit: str) -> dict[str, Any]:
        """Checks, scores, names and keeps a run; gives the answer for its team. Raises `Refusal`."""
        if not self.is_open():
            raise Refusal(403, [f"Submissions closed on {page.closing_time(self.closes)}."])
        if not isinstance(body, dict):
            raise Refusal(422, ["The submission isn't a JSON object with its task, team, description and predictions."])
        task = body.get("task")
        team, problems = team_name(body.get("team"))
        description, description_problems = clean_description(body.get("description", ""))
        if task not in self.answers:
            problems.insert(0, f"No task named {task!r}; the tasks are {', '.join(map(repr, self.answers))}.")
        problems.extend(description_problems)
        if problems:
            raise Refusal(422, problems)
        module = TASKS[task]
        predictions = body.get("predictions")
        problems = module.check_submission(predictions, self.answers[task])
        if problems:
            more = len(problems) - SHOWN_PROBLEMS
            raise Refusal(422, problems[:SHOWN_PROBLEMS] + ([f"And {more} more problems."] if more > 0 else []))
        started = time.perf_counter()
        score = module.evaluate(predictions, self.answers[task])
        seconds = time.perf_counter() - started
        with self.lock:
            run = {
                "task": task,
                "team": team,
                "run": run_name({entry["run"] for entry in self.runs[task]}, self.generator),
                "description": description,
                "time": self.now().astimezone(timezone.utc).isoformat(timespec="milliseconds"),
                "toolkit": toolkit,
                "score": score.to_dict(),
                "seconds": round(seconds, 3),
                "predictions": predictions,
            }
            self.store.save(run)
            self._add(run)
        logger.info("Run %s of %s on %s: %.4f, scored in %.2f s.", run["run"], team, task, score.value, seconds)
        return self.answer(run)

    def answer(self, run: dict[str, Any]) -> dict[str, Any]:
        """What the team is told of its run: its score and the diagnostics participants see."""
        score = run["score"]
        public = TASKS[run["task"]].PUBLIC_DIAGNOSTICS
        return {
            "task": run["task"],
            "team": self.teams[fold(run["team"])],
            "run": run["run"],
            "description": run["description"],
            "time": run["time"],
            "score": {
                "value": score["value"],
                "higher_is_better": score["higher_is_better"],
                "diagnostics": {name: score["diagnostics"][name] for name in public},
            },
        }

    def leaderboard(self, task: str) -> dict[str, Any]:
        """The task's leaderboards, each ranking every run of the task."""
        module = TASKS[task]
        return {
            "task": task,
            "title": module.TITLE,
            "leaderboards": [ranked(board, self.runs[task], self.teams) for board in module.LEADERBOARDS],
        }

    def _add(self, run: dict[str, Any]) -> None:
        """A run on its leaderboard, without its predictions."""
        self.teams.setdefault(fold(run["team"]), run["team"])
        entry = {key: run[key] for key in ("team", "run", "description", "time")}
        diagnostics = run["score"]["diagnostics"]
        public = TASKS[run["task"]].PUBLIC_DIAGNOSTICS
        entry["score"] = {**run["score"], "diagnostics": {name: diagnostics[name] for name in public}}
        entry["when"] = datetime.fromisoformat(run["time"])
        self.runs[run["task"]].append(entry)


def ranked(board: Leaderboard, runs: list[dict[str, Any]], teams: dict[str, str]) -> dict[str, Any]:
    """A leaderboard: the runs ranked by its score, best first, ties to the earlier run, with its columns."""
    sign = -1 if board.higher_is_better else 1
    ordered = sorted(runs, key=lambda run: (sign * board.value(run["score"]), run["when"]))
    return {
        "id": board.id,
        "title": board.title,
        "metric": board.metric,
        "label": board.label,
        "higher_is_better": board.higher_is_better,
        "columns": [{"name": name, "label": label} for name, label in board.columns],
        "runs": [
            {
                "rank": rank,
                "team": teams[fold(run["team"])],
                "run": run["run"],
                "description": run["description"],
                "time": run["time"],
                "value": board.value(run["score"]),
                **{name: run["score"]["diagnostics"][name] for name, _ in board.columns},
            }
            for rank, run in enumerate(ordered, start=1)
        ],
    }


def fold(team: str) -> str:
    """A team's name as compared: case folded, spaces collapsed."""
    return " ".join(team.split()).casefold()


def team_name(value: Any) -> tuple[str, list[str]]:
    """The team's name, trimmed, and its problems: 2 to 40 letters (of any alphabet), digits, spaces, `-` and `_`."""
    if not isinstance(value, str):
        return "", ["Give the team's name."]
    name = unicodedata.normalize("NFC", value).strip()
    shortest, longest = TEAM_LENGTH
    if not shortest <= len(name) <= longest:
        return name, [f"The team's name has {len(name)} characters; give {shortest} to {longest}."]
    for index, character in enumerate(name):
        # A combining mark is part of the letter before it, as in many alphabets.
        mark = unicodedata.category(character).startswith("M") and index and name[index - 1].isalpha()
        if not (character.isalnum() or character in " -_" or mark):
            return name, [f"The team's name holds {character!r}: give letters, digits, spaces, '-' and '_' only."]
    if not any(character.isalnum() for character in name):
        return name, ["The team's name holds no letter or digit."]
    return name, []


def clean_description(value: Any) -> tuple[str, list[str]]:
    """The run's description, trimmed, its line breaks turned to spaces, and its problems: at most 200 characters."""
    if not isinstance(value, str):
        return "", ["The description isn't text."]
    description = " ".join(value.splitlines()).strip()
    if len(description) > MAX_DESCRIPTION:
        return description, [f"The description has {len(description)} characters; give {MAX_DESCRIPTION} at most."]
    return description, []


class TooLarge(Exception):
    pass


async def read_body(request: Request) -> bytes:
    """The request's body, refused past `MAX_BODY` bytes."""
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > MAX_BODY:
        raise TooLarge
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BODY:
            raise TooLarge
        chunks.append(chunk)
    return b"".join(chunks)


def create_app(settings: Settings | None = None, service: Service | None = None) -> FastAPI:
    """The app, over `service`, or over a store made from `settings` (by default, the environment's)."""
    if service is None:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
        settings = settings or Settings.from_environment()
        store = Store(settings.data_dir, settings.dataset, settings.token)
        service = Service(store, settings.closes)
    commit = settings.commit if settings else ""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # The uploader: a saved run wakes it, and it tries again every UPLOAD_INTERVAL while runs wait; when the
        # service stops, it tries once more.
        stop = threading.Event()
        store = service.store

        def upload_pending() -> None:
            while not stop.is_set():
                store.waiting.wait(UPLOAD_INTERVAL)
                store.waiting.clear()
                store.upload_pending()
            store.upload_pending()

        thread = threading.Thread(target=upload_pending, daemon=True)
        thread.start()
        yield
        stop.set()
        store.waiting.set()
        thread.join(UPLOAD_AT_STOP)

    app = FastAPI(title="Leaderboard", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.post("/api/submit")
    async def submit_json(request: Request) -> JSONResponse:
        try:
            body = json.loads(await read_body(request))
        except TooLarge:
            return JSONResponse({"problems": [TOO_LARGE]}, 413)
        except (ValueError, RecursionError):
            return JSONResponse({"problems": ["The submission isn't JSON."]}, 422)
        toolkit = body.get("toolkit") if isinstance(body, dict) else None
        toolkit = toolkit if isinstance(toolkit, str) and len(toolkit) <= 40 else "unknown"
        try:
            answer = await run_in_threadpool(service.submit, body, toolkit)
        except Refusal as refusal:
            return JSONResponse({"problems": refusal.problems}, refusal.status)
        return JSONResponse(answer)

    @app.post("/submit", response_class=HTMLResponse)
    async def submit_form(request: Request) -> HTMLResponse:
        try:
            body = await read_body(request)
        except TooLarge:
            return HTMLResponse(page.result(problems=[TOO_LARGE]), 413)

        async def replay() -> dict[str, Any]:
            return {"type": "http.request", "body": body, "more_body": False}

        async with Request(request.scope, replay).form() as form:
            upload = form.get("file")
            content = None if upload is None or isinstance(upload, str) else await upload.read()
            fields = {"task": form.get("task"), "team": form.get("team"), "description": form.get("description") or ""}
        if content is None:
            return HTMLResponse(page.result(problems=["Choose the predictions' JSON file."]), 422)
        try:
            predictions = json.loads(content)
        except (ValueError, RecursionError):
            return HTMLResponse(page.result(problems=["The file isn't JSON."]), 422)
        try:
            answer = await run_in_threadpool(service.submit, {**fields, "predictions": predictions}, "form")
        except Refusal as refusal:
            return HTMLResponse(page.result(problems=refusal.problems), refusal.status)
        return HTMLResponse(page.result(summary=submission_summary(answer)))

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return page.index([service.leaderboard(task) for task in service.answers], service.closes, service.is_open())

    @app.get("/embed", response_class=HTMLResponse)
    def embed(task: str | None = None) -> HTMLResponse:
        if task is not None and task not in service.answers:
            return HTMLResponse(page.not_found(f"No task named {task!r}."), 404)
        tasks = [task] if task else list(service.answers)
        return HTMLResponse(page.embed([service.leaderboard(name) for name in tasks]))

    @app.get("/api/leaderboard/{task}")
    def leaderboard(task: str) -> JSONResponse:
        if task not in service.answers:
            return JSONResponse({"problems": [f"No task named {task!r}."]}, 404)
        return JSONResponse(service.leaderboard(task))

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "tasks": list(service.answers),
            "toolkit": lorentz_toolkit.__version__,
            "commit": commit,
            "pending": len(service.store.pending),
        }

    return app
