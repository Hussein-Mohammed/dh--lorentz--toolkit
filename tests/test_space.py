import json
import random
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import uvicorn
from fastapi.testclient import TestClient

import app as space
import lorentz_toolkit
from app import MAX_BODY, Service, Settings, create_app
from lorentz_toolkit.runs import ADJECTIVES, NOUNS
from lorentz_toolkit.submit import SubmissionError, submit
from lorentz_toolkit.tasks import TASKS, Leaderboard, Score, colophons
from space_fixtures import CLOSES, HALF, PERFECT, Clock, body, store_folder
from store import Store
from stub import free_port


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    return store_folder(tmp_path)


def make_service(folder: Path, clock: Clock, seed: int = 0) -> Service:
    return Service(Store(folder), CLOSES, now=clock, generator=random.Random(seed))


@pytest.fixture
def client(folder: Path, clock: Clock) -> Iterator[TestClient]:
    with TestClient(create_app(service=make_service(folder, clock))) as client:
        yield client


def stored(folder: Path, task: str = "colophons") -> list[dict[str, Any]]:
    files = sorted((folder / "submissions" / task).glob("*.json"))
    return [json.loads(path.read_text(encoding="utf-8")) for path in files]


# Submitting


def test_a_run_is_scored_and_answered_with_the_public_diagnostics(client: TestClient, folder: Path) -> None:
    response = client.post("/api/submit", json=body(description="Perfect boxes", toolkit="0.1.0"))
    assert response.status_code == 200
    answer = response.json()
    assert set(answer) == {"task", "team", "run", "description", "time", "score"}
    assert answer["task"] == "colophons"
    assert answer["team"] == "Scriptorium"
    assert answer["description"] == "Perfect boxes"
    assert answer["time"] == "2026-12-07T10:15:30.000+00:00"
    assert answer["score"]["value"] == 1.0
    assert answer["score"]["higher_is_better"] is True
    assert list(answer["score"]["diagnostics"]) == list(colophons.PUBLIC_DIAGNOSTICS)

    (path,) = (folder / "submissions" / "colophons").glob("*.json")
    assert path.name == f"20261207T101530Z-{answer['run']}.json"
    run = json.loads(path.read_text(encoding="utf-8"))
    assert {key: run[key] for key in ("task", "team", "run", "description", "time", "toolkit")} == {
        **{key: answer[key] for key in ("task", "team", "run", "description", "time")},
        "toolkit": "0.1.0",
    }
    assert run["predictions"] == PERFECT
    assert run["score"]["diagnostics"]["by_manuscript"]["m0004"]["recall"] == 1.0
    assert "recall_by_feature" in run["score"]["diagnostics"]


def test_a_run_without_the_toolkits_version(client: TestClient, folder: Path) -> None:
    client.post("/api/submit", json=body(toolkit=["0.1.0"]))
    assert stored(folder)[0]["toolkit"] == "unknown"


@pytest.mark.parametrize(
    ("submission", "problem"),
    [
        (body(task="passim"), "No task named 'passim'; the tasks are 'colophons'."),
        (body(team="S"), "The team's name has 1 characters; give 2 to 40."),
        (body(team="  S  "), "The team's name has 1 characters; give 2 to 40."),
        (body(team="x" * 41), "The team's name has 41 characters; give 2 to 40."),
        (body(team="Team <script>"), "The team's name holds '<': give letters, digits, spaces, '-' and '_' only."),
        (body(team="Team\tA"), "The team's name holds '\\t': give letters, digits, spaces, '-' and '_' only."),
        (body(team=" -- "), "The team's name holds no letter or digit."),
        (body(team=None), "Give the team's name."),
        (body(team=7), "Give the team's name."),
        (body(description="x" * 201), "The description has 201 characters; give 200 at most."),
        (body(description=5), "The description isn't text."),
        (body({"0005": [{"box": [0, 0, 0, 5]}]}), "Page 0005, box 1: a box of zero width or height."),
        (body({"0005": [{"box": [0, 0, 9, 9]}] * 21}), "Page 0005: 21 boxes; at most 20 a page."),
        (body({"0003": []}), "Page '0003' isn't one of the split's pages."),
        (body([]), "The submission isn't a mapping of the pages' ids to their boxes."),
        ([], "The submission isn't a JSON object with its task, team, description and predictions."),
    ],
)
def test_refusals(client: TestClient, folder: Path, submission: Any, problem: str) -> None:
    response = client.post("/api/submit", json=submission)
    assert response.status_code == 422
    assert response.json() == {"problems": [problem]}
    assert stored(folder) == []


def test_team_names_of_any_alphabet(client: TestClient) -> None:
    for team in ("Équipe Ω", "Команда_1", "क्षितिज", "équipe-2"):
        assert client.post("/api/submit", json=body(team=team)).status_code == 200, team


def test_several_problems_at_once(client: TestClient) -> None:
    response = client.post("/api/submit", json=body(task="passim", team="S", description="x" * 201))
    assert len(response.json()["problems"]) == 3


def test_many_problems_are_shortened(client: TestClient) -> None:
    response = client.post("/api/submit", json=body({f"x{index}": [] for index in range(30)}))
    problems = response.json()["problems"]
    assert len(problems) == 21
    assert problems[-1] == "And 10 more problems."


def test_a_body_that_isnt_json(client: TestClient) -> None:
    response = client.post("/api/submit", content=b"{", headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json() == {"problems": ["The submission isn't JSON."]}


def test_submissions_close(client: TestClient, clock: Clock, folder: Path) -> None:
    clock.time = CLOSES - timedelta(seconds=1)
    assert client.post("/api/submit", json=body()).status_code == 200
    clock.time = CLOSES
    response = client.post("/api/submit", json=body())
    assert response.status_code == 403
    assert response.json() == {"problems": ["Submissions closed on Friday 11 December 2026 at 23:59 CET."]}
    assert len(stored(folder)) == 1
    index = client.get("/").text
    assert "Submissions closed on Friday 11 December 2026 at 23:59 CET." in index
    assert "<form" not in index


def test_a_body_over_10_mb_is_refused(client: TestClient, folder: Path) -> None:
    large = b" " * (MAX_BODY + 1)
    response = client.post("/api/submit", content=large, headers={"Content-Type": "application/json"})
    assert response.status_code == 413
    assert response.json() == {"problems": ["The submission is over 10 MB."]}
    # Without a length given, as it comes.
    chunks = iter([b" " * 2**20] * 11)
    response = client.post("/api/submit", content=chunks, headers={"Content-Type": "application/json"})
    assert response.status_code == 413
    response = client.post("/submit", data={"task": "colophons", "team": "Scriptorium"}, files={"file": large})
    assert response.status_code == 413
    assert "The submission is over 10 MB." in response.text
    assert stored(folder) == []


def test_a_description_is_cleaned_stored_shown_and_escaped(client: TestClient, folder: Path) -> None:
    description = " Boxes <b>around</b>\nthe last\r\nlines\n"
    answer = client.post("/api/submit", json=body(description=description)).json()
    assert answer["description"] == "Boxes <b>around</b> the last lines"
    assert stored(folder)[0]["description"] == "Boxes <b>around</b> the last lines"
    assert client.get("/api/leaderboard/colophons").json()["runs"][0]["description"] == answer["description"]
    for path in ("/", "/embed"):
        text = client.get(path).text
        assert "Boxes &lt;b&gt;around&lt;/b&gt; the last lines" in text
        assert "<b>around" not in text


def test_a_description_of_200_characters_is_kept_whole(client: TestClient) -> None:
    assert client.post("/api/submit", json=body(description="x" * 200)).json()["description"] == "x" * 200


def test_teams_are_compared_regardless_of_case_and_spacing(client: TestClient, clock: Clock) -> None:
    first = client.post("/api/submit", json=body(team="Scriptorium  Bonum")).json()
    clock.advance()
    second = client.post("/api/submit", json=body(HALF, team=" scriptorium bonum ")).json()
    assert first["team"] == second["team"] == "Scriptorium  Bonum"
    runs = client.get("/api/leaderboard/colophons").json()["runs"]
    assert [run["team"] for run in runs] == ["Scriptorium  Bonum"] * 2


def test_runs_sent_at_once_get_distinct_names(folder: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:
    names = [f"{adjective}-{noun}" for adjective in ADJECTIVES for noun in NOUNS]

    def first_free(taken: set[str], generator: random.Random) -> str:
        time.sleep(0.01)  # long enough for the other threads to look at the same names taken
        return next(name for name in names if name not in taken)

    monkeypatch.setattr(space, "run_name", first_free)
    service = make_service(folder, clock)
    with ThreadPoolExecutor(8) as pool:
        runs = list(
            pool.map(lambda team: service.submit(body(team=team), "test")["run"], [f"Team {i}" for i in range(16)])
        )
    assert sorted(runs) == sorted(names[:16])
    assert sorted(run["run"] for run in stored(folder)) == sorted(names[:16])


# The leaderboard


def test_the_leaderboard_ranks_by_the_headline_ties_to_the_earlier_run(client: TestClient, clock: Clock) -> None:
    for team, predictions in (("Alpha", PERFECT), ("Beta", HALF), ("Gamma", PERFECT)):
        client.post("/api/submit", json=body(predictions, team=team))
        clock.advance()
    board = client.get("/api/leaderboard/colophons").json()
    assert board["title"] == "Find the colophons"
    assert board["headline"] == "F1 at IoU 0.5"
    assert board["higher_is_better"] is True
    assert board["columns"] == ["precision", "recall"]
    assert [(run["rank"], run["team"], run["value"]) for run in board["runs"]] == [
        (1, "Alpha", 1.0),
        (2, "Gamma", 1.0),
        (3, "Beta", 0.5),
    ]
    assert board["runs"][2]["precision"] == 1.0
    assert board["runs"][2]["recall"] == pytest.approx(1 / 3)
    assert set(board["runs"][0]) == {"rank", "team", "run", "description", "time", "value", "precision", "recall"}


def test_lower_is_better_reverses_the_order(tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:
    """A task whose headline is the number of regions given, lower better."""
    toy = SimpleNamespace(
        NAME="toy",
        TITLE="Fewest regions",
        LEADERBOARDS=(Leaderboard("toy", "Toy", "regions", "value", "Regions", (), False),),
        PUBLIC_DIAGNOSTICS=("pages",),
        answers=lambda folder, split, answers_file=None: {"a": {}, "b": {}},
        check_submission=lambda predictions, answers: [],
        evaluate=lambda predictions, answers: Score(
            float(sum(map(len, predictions.values()))), False, {"pages": len(predictions), "hidden": 1}
        ),
    )
    monkeypatch.setitem(TASKS, "toy", toy)
    folder = store_folder(tmp_path)
    (folder / "answers" / "toy").mkdir()
    (folder / "answers" / "toy" / "test.jsonl").write_text("", encoding="utf-8")
    service = make_service(folder, clock)
    for team, predictions in (("Many", {"a": [1, 2, 3]}), ("Few", {"a": [1]}), ("Some", {"a": [1, 2]})):
        answer = service.submit(body(predictions, team=team, task="toy"), "test")
        assert answer["score"]["diagnostics"] == {"pages": 1}
        clock.advance()
    board = service.leaderboard("toy")
    assert board["higher_is_better"] is False
    assert [run["team"] for run in board["runs"]] == ["Few", "Some", "Many"]


def test_times_in_leiden_time(client: TestClient) -> None:
    client.post("/api/submit", json=body())
    assert "7 Dec 11:15" in client.get("/").text
    assert "Time (CET)" in client.get("/embed").text


def test_a_stored_team_name_holding_script_is_escaped(folder: Path, clock: Clock) -> None:
    service = make_service(folder, clock)
    service.submit(body(description="<script>alert(2)</script>"), "test")
    (path,) = (folder / "submissions" / "colophons").glob("*.json")
    run = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**run, "team": "<script>alert(1)</script>"}), encoding="utf-8")
    with TestClient(create_app(service=make_service(folder, clock))) as client:
        for page in ("/", "/embed"):
            text = client.get(page).text
            assert "&lt;script&gt;alert(1)&lt;/script&gt;" in text
            assert "&lt;script&gt;alert(2)&lt;/script&gt;" in text
            assert "<script>" not in text


def test_the_baselines_are_set_apart(client: TestClient) -> None:
    client.post("/api/submit", json=body(team="baselines", description="Baseline: last-lines"))
    assert '<tr class="baseline">' in client.get("/").text


# The pages


def test_the_form(client: TestClient, folder: Path) -> None:
    fields = {"task": "colophons", "team": "Scriptorium", "description": "From the form"}
    files = {"file": ("predictions.json", json.dumps(PERFECT), "application/json")}
    response = client.post("/submit", data=fields, files=files)
    assert response.status_code == 200
    assert "Your run is on the leaderboard" in response.text
    assert "Description: From the form" in response.text
    assert "Colophons, F1 at IoU 0.5: 1.0000 (higher is better)" in response.text
    assert stored(folder)[0]["toolkit"] == "form"


def test_the_form_without_a_description(client: TestClient, folder: Path) -> None:
    files = {"file": ("predictions.json", json.dumps(PERFECT), "application/json")}
    assert client.post("/submit", data={"task": "colophons", "team": "Scriptorium"}, files=files).status_code == 200
    assert stored(folder)[0]["description"] == ""


@pytest.mark.parametrize(
    ("fields", "file", "problem"),
    [
        ({"team": "Team <b>"}, json.dumps(PERFECT), "The team&#x27;s name holds &#x27;&lt;&#x27;"),
        ({}, "{", "The file isn&#x27;t JSON."),
        ({}, None, "Choose the predictions&#x27; JSON file."),
        ({}, json.dumps({"0003": []}), "Page &#x27;0003&#x27; isn&#x27;t one of the split&#x27;s pages."),
    ],
)
def test_the_form_refuses(client: TestClient, folder: Path, fields: dict[str, str], file: Any, problem: str) -> None:
    data = {"task": "colophons", "team": "Scriptorium", **fields}
    files = {"file": ("predictions.json", file, "application/json")} if file is not None else None
    response = client.post("/submit", data=data, files=files)
    assert response.status_code == 422
    assert "The submission was refused" in response.text
    assert problem in response.text
    assert stored(folder) == []


def test_the_page(client: TestClient) -> None:
    text = client.get("/").text
    assert "No runs yet." in text
    client.post("/api/submit", json=body())
    text = client.get("/").text
    assert "Find the colophons" in text
    assert "Submissions are open until Friday 11 December 2026 at 23:59 CET." in text
    assert 'submit(predictions, team="your team", task="colophons"' in text
    assert '<form method="post" action="submit"' in text
    assert "<table>" in text


def test_embed(client: TestClient) -> None:
    client.post("/api/submit", json=body())
    for path in ("/embed", "/embed?task=colophons"):
        response = client.get(path)
        assert response.status_code == 200
        assert "<table>" in response.text
        assert "<form" not in response.text
        assert "x-frame-options" not in response.headers
    response = client.get("/embed?task=passim")
    assert response.status_code == 404
    assert "No task named &#x27;passim&#x27;." in response.text


def test_the_leaderboard_of_an_unknown_task(client: TestClient) -> None:
    response = client.get("/api/leaderboard/passim")
    assert response.status_code == 404
    assert response.json() == {"problems": ["No task named 'passim'."]}


def test_health(folder: Path) -> None:
    with TestClient(create_app(Settings(data_dir=str(folder), commit="abc1234"))) as client:
        assert client.get("/health").json() == {
            "status": "ok",
            "tasks": ["colophons"],
            "toolkit": lorentz_toolkit.__version__,
            "commit": "abc1234",
            "pending": 0,
        }


def test_the_settings_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DATASET", "HF_TOKEN", "DATA_DIR", "CLOSES", "TOOLKIT_COMMIT"):
        monkeypatch.delenv(name, raising=False)
    assert Settings.from_environment() == Settings()
    assert Settings().closes == CLOSES
    monkeypatch.setenv("DATASET", "someone/answers")
    monkeypatch.setenv("CLOSES", "2026-12-12T12:00:00+01:00")
    settings = Settings.from_environment()
    assert settings.dataset == "someone/answers"
    assert settings.closes == CLOSES + timedelta(hours=12, minutes=1)


def test_the_leaderboards_are_rebuilt_after_a_restart(folder: Path, clock: Clock) -> None:
    service = make_service(folder, clock)
    service.submit(body(team="Scriptorium"), "test")
    clock.advance()
    service.submit(body(HALF, team="scriptorium", description="Half"), "test")
    restarted = make_service(folder, clock)
    assert restarted.leaderboard("colophons") == service.leaderboard("colophons")
    clock.advance()
    answer = restarted.submit(body(team="SCRIPTORIUM"), "test")
    assert answer["team"] == "Scriptorium"
    assert len({run["run"] for run in restarted.leaderboard("colophons")["runs"]}) == 3


def test_no_route_serves_the_answers(client: TestClient) -> None:
    client.post("/api/submit", json=body())
    for path in ("/answers/colophons/test.jsonl", "/submissions/colophons", "/docs", "/openapi.json", "/redoc"):
        assert client.get(path).status_code == 404, path
    for path in ("/", "/embed", "/api/leaderboard/colophons", "/health"):
        text = client.get(path).text
        assert "Shelfmark 1" not in text
        assert "heurist_id" not in text
        assert "by_manuscript" not in text


# The toolkit's client against the service


@pytest.fixture
def served(folder: Path, clock: Clock) -> Iterator[str]:
    """The app served by uvicorn on a free port."""
    config = uvicorn.Config(create_app(service=make_service(folder, clock)), port=free_port(), log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    yield f"http://127.0.0.1:{config.port}"
    server.should_exit = True
    thread.join(5)


def test_submit_gets_the_answer(served: str, folder: Path) -> None:
    answer = submit(PERFECT, "Scriptorium", "colophons", "Perfect boxes", url=served)
    assert answer["score"]["value"] == 1.0
    assert list(answer["score"]["diagnostics"]) == list(colophons.PUBLIC_DIAGNOSTICS)
    assert stored(folder)[0]["toolkit"] == lorentz_toolkit.__version__


def test_submit_raises_with_the_problems(served: str, clock: Clock) -> None:
    with pytest.raises(SubmissionError) as raised:
        submit({"0005": [{"box": [0, 0, 9, 9]}] * 21}, "S", "colophons", url=served)
    assert raised.value.status == 422
    assert raised.value.problems == [
        "The team's name has 1 characters; give 2 to 40.",
    ]
    with pytest.raises(SubmissionError) as raised:
        submit({"0005": [{"box": [0, 0, 9, 9]}] * 21}, "Scriptorium", "colophons", url=served)
    assert raised.value.problems == ["Page 0005: 21 boxes; at most 20 a page."]
    clock.time = CLOSES
    with pytest.raises(SubmissionError) as raised:
        submit(PERFECT, "Scriptorium", "colophons", url=served)
    assert raised.value.status == 403
    assert raised.value.problems == ["Submissions closed on Friday 11 December 2026 at 23:59 CET."]
