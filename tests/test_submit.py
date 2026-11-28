import json
import logging
import socket
from pathlib import Path
from typing import Any

import pytest

import lorentz_toolkit
from lorentz_toolkit import cli, submit
from lorentz_toolkit.submit import SubmissionError, submission_summary
from stub import stub_service

PREDICTIONS = {"0005": [{"box": [10, 154, 80, 30]}]}

DIAGNOSTICS = {
    "precision": 1.0,
    "recall": 1 / 3,
    "f1_iou_0.25": 0.5,
    "f1_iou_0.75": 0.5,
    "mean_iou": 1 / 3,
    "pages": 2,
    "colophons": 3,
    "predictions": 1,
    "true_positives": 1,
    "false_positives": 0,
    "misses": 2,
}

ANSWER: dict[str, Any] = {
    "task": "colophons",
    "team": "Scriptorium",
    "run": "quiet-quill",
    "description": "Boxes around the last lines",
    "time": "2026-12-07T10:15:30+00:00",
    "score": {"value": 0.5, "higher_is_better": True, "diagnostics": DIAGNOSTICS},
}


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_submit_sends_the_predictions_and_gives_the_answer() -> None:
    with stub_service((200, ANSWER)) as stub:
        answer = submit.submit(PREDICTIONS, "Scriptorium", "colophons", "Boxes around the last lines", url=stub.url)
    assert answer == ANSWER
    (request,) = stub.received
    assert request["path"] == "/api/submit"
    assert request["body"] == {
        "task": "colophons",
        "team": "Scriptorium",
        "description": "Boxes around the last lines",
        "predictions": PREDICTIONS,
        "toolkit": lorentz_toolkit.__version__,
    }


def test_submit_sends_arrays_as_lists() -> None:
    class Array:
        def tolist(self) -> list[int]:
            return [10, 154, 80, 30]

    with stub_service((200, ANSWER)) as stub:
        submit.submit({"0005": [{"box": Array()}]}, "Scriptorium", "colophons", url=stub.url + "/")
    assert stub.received[0]["body"]["predictions"] == PREDICTIONS


@pytest.mark.parametrize("status", [422, 403, 413])
def test_a_refusal_raises_with_its_problems(status: int) -> None:
    problems = ["Page 0005: 35 regions; at most 20 a page.", "Page 'x' isn't one of the split's pages."]
    with stub_service((status, {"problems": problems})) as stub, pytest.raises(SubmissionError) as raised:
        submit.submit(PREDICTIONS, "Scriptorium", "colophons", url=stub.url)
    assert raised.value.problems == problems
    assert raised.value.status == status
    assert str(raised.value) == "\n".join(problems)


def test_a_refusal_without_problems_gives_its_status() -> None:
    with stub_service((404, {"detail": "Not Found"})) as stub, pytest.raises(SubmissionError) as raised:
        submit.submit(PREDICTIONS, "Scriptorium", "colophons", url=stub.url)
    assert raised.value.problems == ["The scoring service refused the submission: 404 Not Found."]


def test_a_starting_service_is_tried_again(caplog: pytest.LogCaptureFixture) -> None:
    responses = (503, {}), (502, {}), (200, ANSWER)
    with caplog.at_level(logging.WARNING, logger="lorentz_toolkit"), stub_service(*responses) as stub:
        answer = submit.submit(PREDICTIONS, "Scriptorium", "colophons", url=stub.url, wait=0)
    assert answer == ANSWER
    assert len(stub.received) == 3
    assert caplog.messages == ["The scoring service is starting; trying again in 0 s."] * 2


def test_a_service_that_never_starts_raises_after_five_tries(caplog: pytest.LogCaptureFixture) -> None:
    with stub_service(*[(504, {})] * 5) as stub, pytest.raises(SubmissionError, match="still starting") as raised:
        submit.submit(PREDICTIONS, "Scriptorium", "colophons", url=stub.url, wait=0)
    assert len(stub.received) == 5
    assert raised.value.status is None
    assert "it answers 504" in str(raised.value)
    assert len(caplog.messages) == 4


def test_connections_refused_are_tried_again(caplog: pytest.LogCaptureFixture) -> None:
    with pytest.raises(SubmissionError, match="it refuses connections"):
        submit.submit(PREDICTIONS, "Scriptorium", "colophons", url=f"http://127.0.0.1:{free_port()}", wait=0)
    assert len(caplog.messages) == 4


def test_a_service_that_cant_be_reached_raises_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    def unreachable(*args: Any, **kwargs: Any) -> None:
        raise submit.urllib.error.URLError(socket.gaierror(8, "nodename nor servname provided"))

    monkeypatch.setattr(submit.urllib.request, "urlopen", unreachable)
    with pytest.raises(SubmissionError, match="can't be reached"):
        submit.submit(PREDICTIONS, "Scriptorium", "colophons", wait=0)


def test_the_summary_gives_the_run_and_its_score() -> None:
    assert submission_summary(ANSWER).splitlines() == [
        "Team Scriptorium, run quiet-quill, 2026-12-07 11:15 CET",
        "Description: Boxes around the last lines",
        "F1 at IoU 0.5: 0.5000 (higher is better)",
        "precision 1.0000, recall 0.3333; F1 at IoU 0.25 0.5000, at 0.75 0.5000; mean IoU 0.3333",
        "2 pages, 3 colophons, 1 regions: 1 found, 0 false positives, 2 missed",
    ]


def test_the_summary_of_a_task_the_toolkit_doesnt_know() -> None:
    answer = {**ANSWER, "task": "passim", "description": "", "score": {**ANSWER["score"], "diagnostics": {"ndcg": 1}}}
    assert submission_summary(answer).splitlines() == [
        "Team Scriptorium, run quiet-quill, 2026-12-07 11:15 CET",
        "Score: 0.5000 (higher is better)",
        "ndcg: 1",
    ]


def test_the_command_line_submits(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps(PREDICTIONS), encoding="utf-8")
    arguments = ["submit", "colophons", str(predictions), "--team", "Scriptorium", "--description", "Last lines"]
    with stub_service((200, ANSWER)) as stub:
        assert cli.main([*arguments, "--url", stub.url]) == 0
    assert stub.received[0]["body"]["description"] == "Last lines"
    assert capsys.readouterr().out == submission_summary(ANSWER) + "\n"


def test_the_command_line_shows_a_refusals_problems(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps(PREDICTIONS), encoding="utf-8")
    with stub_service((403, {"problems": ["Submissions closed on 2026-12-11 at 23:59 CET."]})) as stub:
        assert cli.main(["submit", "colophons", str(predictions), "--team", "Scriptorium", "--url", stub.url]) == 1
    assert capsys.readouterr().err == "Submissions closed on 2026-12-11 at 23:59 CET.\n"
