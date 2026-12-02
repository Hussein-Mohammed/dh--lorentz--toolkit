import json
import random
import re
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
from lorentz_toolkit.tasks import TASKS, Leaderboard, Score, beginnings, colophons, decorations
from space_fixtures import CLOSES, HALF, PERFECT, Clock, add_beginnings, add_decorations, body, store_folder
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


def runs(client: TestClient, task: str = "colophons") -> list[dict[str, Any]]:
    """The runs on the task's first leaderboard."""
    return client.get(f"/api/leaderboard/{task}").json()["leaderboards"][0]["runs"]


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
    assert "<form" not in index
    assert "<summary>Submit</summary>" not in index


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
    assert runs(client)[0]["description"] == answer["description"]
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
    assert [run["team"] for run in runs(client)] == ["Scriptorium  Bonum"] * 2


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


def test_the_leaderboard_ranks_by_its_score_ties_to_the_earlier_run(client: TestClient, clock: Clock) -> None:
    for team, predictions in (("Alpha", PERFECT), ("Beta", HALF), ("Gamma", PERFECT)):
        client.post("/api/submit", json=body(predictions, team=team))
        clock.advance()
    task = client.get("/api/leaderboard/colophons").json()
    assert set(task) == {"task", "title", "leaderboards"}
    assert (task["task"], task["title"]) == ("colophons", "Find the colophons")
    (board,) = task["leaderboards"]
    assert {key: value for key, value in board.items() if key != "runs"} == {
        "id": "colophons",
        "title": "Colophons",
        "metric": "f1_iou_0.5",
        "label": "F1 at IoU 0.5",
        "higher_is_better": True,
        "columns": [{"name": "precision", "label": "Precision"}, {"name": "recall", "label": "Recall"}],
    }
    assert [(run["rank"], run["team"], run["value"]) for run in board["runs"]] == [
        (1, "Alpha", 1.0),
        (2, "Gamma", 1.0),
        (3, "Beta", 0.5),
    ]
    assert board["runs"][2]["precision"] == 1.0
    assert board["runs"][2]["recall"] == pytest.approx(1 / 3)
    assert set(board["runs"][0]) == {"rank", "team", "run", "description", "time", "value", "precision", "recall"}


def test_the_colophons_stored_runs_rank_as_before(folder: Path, clock: Clock) -> None:
    """Runs saved before the leaderboards were per subtask, kept with their score, value and diagnostics."""
    diagnostics = {name: 0.5 for name in colophons.PUBLIC_DIAGNOSTICS}
    for minute, (name, value, recall) in enumerate((("calm-reed", 0.25, 0.2), ("bold-owl", 0.75, 0.9))):
        run = {
            "task": "colophons",
            "team": "baselines",
            "run": name,
            "description": f"Baseline: {name}",
            "time": f"2026-12-01T10:0{minute}:00.000+00:00",
            "toolkit": "0.1.0",
            "score": {
                "value": value,
                "higher_is_better": True,
                "diagnostics": {**diagnostics, "recall": recall, "by_manuscript": {}, "recall_by_feature": {}},
            },
            "seconds": 0.1,
            "predictions": {},
        }
        path = folder / "submissions" / "colophons" / f"20261201T100{minute}00Z-{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(run), encoding="utf-8")
    (board,) = make_service(folder, clock).leaderboard("colophons")["leaderboards"]
    assert [(run["run"], run["value"], run["precision"], run["recall"]) for run in board["runs"]] == [
        ("bold-owl", 0.75, 0.5, 0.9),
        ("calm-reed", 0.25, 0.5, 0.2),
    ]


def two_boards(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clock: Clock) -> Service:
    """A task with two leaderboards: by the number of regions given, more better; by the pages given, fewer better,
    the regions beside it. Its runs' scores keep a diagnostic hidden."""
    toy = SimpleNamespace(
        NAME="toy",
        TITLE="Regions and pages",
        LEADERBOARDS=(
            Leaderboard("toy-regions", "Toy — regions", "regions", "value", "Regions", ()),
            Leaderboard("toy-pages", "Toy — pages", "pages", "pages", "Pages", (("regions", "Regions"),), False),
        ),
        PUBLIC_DIAGNOSTICS=("pages", "regions"),
        answers=lambda folder, split, answers_file=None: {"a": {}, "b": {}},
        check_submission=lambda predictions, answers: [],
        evaluate=lambda predictions, answers: Score(
            float(sum(map(len, predictions.values()))),
            True,
            {"pages": len(predictions), "regions": sum(map(len, predictions.values())), "hidden": 1},
        ),
    )
    monkeypatch.setitem(TASKS, "toy", toy)
    folder = store_folder(tmp_path)
    (folder / "answers" / "toy").mkdir()
    (folder / "answers" / "toy" / "test.jsonl").write_text("", encoding="utf-8")
    return make_service(folder, clock)


def test_every_run_is_ranked_on_each_leaderboard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clock: Clock) -> None:
    service = two_boards(monkeypatch, tmp_path, clock)
    submitted = (
        ("One", {"a": [1]}),
        ("Many", {"a": [1, 2], "b": [3, 4]}),
        ("Wide", {"a": [1], "b": [2]}),
        ("Tall", {"a": [1, 2, 3, 4]}),
    )
    for team, predictions in submitted:
        answer = service.submit(body(predictions, team=team, task="toy"), "test")
        assert set(answer["score"]["diagnostics"]) == {"pages", "regions"}
        clock.advance()
    regions, pages = service.leaderboard("toy")["leaderboards"]
    # Ties go to the earlier run: Many before Tall, One before Tall.
    assert [(run["team"], run["value"]) for run in regions["runs"]] == [
        ("Many", 4.0),
        ("Tall", 4.0),
        ("Wide", 2.0),
        ("One", 1.0),
    ]
    assert pages["higher_is_better"] is False
    assert [(run["team"], run["value"], run["regions"]) for run in pages["runs"]] == [
        ("One", 1, 1),
        ("Tall", 1, 4),
        ("Many", 2, 4),
        ("Wide", 2, 2),
    ]
    assert [run["rank"] for run in pages["runs"]] == [1, 2, 3, 4]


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
            assert "<script>alert" not in text
            assert text.count("<script>") == 1  # the tabs' own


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
    assert "Find the colophons" not in text  # the tabs name the leaderboards; no line on the task above them
    assert '<h1>Leaderboard</h1><p class="muted">Universal Access to Medieval Manuscripts<br>Lorentz Center' in text
    # Nothing more than the heading above the tabs; the form folded behind its button under the table.
    assert "Submissions are open" not in text
    assert "submit(predictions" not in text
    assert '</table></div><details class="submit"><summary>Submit</summary><form method="post" action="submit"' in text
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
    assert len({run["run"] for run in restarted.leaderboard("colophons")["leaderboards"][0]["runs"]}) == 3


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


# The tabs


def test_a_tab_per_leaderboard_each_with_its_tasks_form(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clock: Clock
) -> None:
    service = two_boards(monkeypatch, tmp_path, clock)
    service.submit(body(team="Scriptorium"), "test")
    with TestClient(create_app(service=service)) as client:
        text = client.get("/").text
    nav = re.search(r'<nav class="tabs"[^>]*>(.*?)</nav>', text).group(1)
    assert re.findall(r'<a href="#([\w-]+)">([^<]+)</a>', nav) == [
        ("colophons", "Colophons"),
        ("toy-regions", "Toy — regions"),
        ("toy-pages", "Toy — pages"),
    ]
    sections = dict(re.findall(r'<section id="([\w-]+)" class="tab">(.*?)</section>', text))
    assert list(sections) == ["colophons", "toy-regions", "toy-pages"]
    # Every tab shows, until the script hides all but one: without it, they follow one another.
    assert not re.search(r"<section[^>]*hidden", text)
    assert "Ranked by" not in text
    for tab, task in (("colophons", "colophons"), ("toy-regions", "toy"), ("toy-pages", "toy")):
        assert f'<input type="hidden" name="task" value="{task}">' in sections[tab]
        assert sections[tab].count("<summary>Submit</summary>") == 1
    assert "<table>" in sections["colophons"]
    assert "No runs yet." in sections["toy-pages"]


def test_the_tabs_script_opens_the_tab_the_address_names_or_the_first(client: TestClient) -> None:
    for path in ("/", "/embed"):
        script = re.search(r"<script>(.*?)</script>", client.get(path).text, flags=re.DOTALL).group(1)
        assert 'addEventListener("hashchange"' in script
        assert "show(location.hash.slice(1))" in script
        assert "links[0]" in script
        assert "src=" not in script


def test_embed_shows_the_tabs_without_forms(client: TestClient) -> None:
    client.post("/api/submit", json=body())
    text = client.get("/embed").text
    assert '<nav class="tabs" aria-label="Leaderboards"><a href="#colophons">Colophons</a></nav>' in text
    assert '<section id="colophons" class="tab">' in text
    assert "<form" not in text
    assert "<h1>" not in text


def test_the_beginnings_scored_with_the_inventory_beside_their_answers(tmp_path: Path, clock: Clock) -> None:
    folder = store_folder(tmp_path)
    add_beginnings(tmp_path, folder)
    with TestClient(create_app(service=make_service(folder, clock))) as client:
        assert client.get("/health").json()["tasks"] == ["colophons", "beginnings"]
        unknown = {"0004": [{"point": [10, 20], "records": [999]}]}
        response = client.post("/api/submit", json=body(unknown, task="beginnings"))
        assert response.json() == {"problems": ["Page 0004, point 1: its record 999 isn't in the inventory."]}
        # Page 0004's first text found and linked; its second (not in the inventory) and page 0005's missed.
        found = {"0004": [{"point": [10, 20], "records": [101]}]}
        answer = client.post("/api/submit", json=body(found, task="beginnings")).json()
        assert list(answer["score"]["diagnostics"]) == list(beginnings.PUBLIC_DIAGNOSTICS)
        boards = client.get("/api/leaderboard/beginnings").json()["leaderboards"]
        assert [board["id"] for board in boards] == ["beginnings-identification", "beginnings-linking"]
        identification, linking = (board["runs"][0] for board in boards)
        assert identification["value"] == pytest.approx(2 / 4)
        assert linking["value"] == pytest.approx(2 / 3)
        assert (linking["links_precision"], linking["links_recall"]) == (1.0, 0.5)
        text = client.get("/").text
        assert '<a href="#beginnings-linking">Beginnings — linking</a>' in text
        assert text.count('<input type="hidden" name="task" value="beginnings">') == 2


def test_the_decorations_checked_against_the_pages_beside_their_answers(tmp_path: Path, clock: Clock) -> None:
    folder = store_folder(tmp_path)
    add_decorations(tmp_path, folder)
    with TestClient(create_app(service=make_service(folder, clock))) as client:
        assert client.get("/health").json()["tasks"] == ["colophons", "decorations"]
        response = client.post("/api/submit", json=body({"0005": {"page": "m0003-0001"}}, task="decorations"))
        assert response.json() == {"problems": ["Item 0005: 'm0003-0001' isn't a page of its manuscript, m0004."]}
        # Item 0003's page and region, item 0004's page alone.
        found = {"0003": {"page": "m0003-0002", "box": [10, 20, 50, 60]}, "0004": {"page": "m0003-0004"}}
        answer = client.post("/api/submit", json=body(found, task="decorations")).json()
        assert list(answer["score"]["diagnostics"]) == list(decorations.PUBLIC_DIAGNOSTICS)
        location, region = client.get("/api/leaderboard/decorations").json()["leaderboards"]
        assert (location["id"], location["columns"]) == ("decorations-location", [])
        assert location["runs"][0]["value"] == pytest.approx(2 / 3)
        assert (region["runs"][0]["value"], region["runs"][0]["mean_iou"]) == (pytest.approx(1 / 3), 0.5)
