import random
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import app as space
from app import Service, create_app
from space_fixtures import CLOSES, Clock, body, store_folder
from store import Store


class FakeApi:
    """Stands for `HfApi`: records the commits, refuses the first `failures`, and holds each until `released`."""

    def __init__(self, failures: int = 0) -> None:
        self.failures = failures
        self.attempts = 0
        self.uploads: list[dict[str, Any]] = []
        self.released = threading.Event()
        self.released.set()

    def create_commit(self, repo_id: str, operations: list[Any], repo_type: str, commit_message: str) -> None:
        self.released.wait(5)
        self.attempts += 1
        if self.failures:
            self.failures -= 1
            raise RuntimeError("429 Too Many Requests")
        files = {operation.path_in_repo: operation.path_or_fileobj for operation in operations}
        self.uploads.append(
            {"repo_id": repo_id, "repo_type": repo_type, "commit_message": commit_message, "files": files}
        )


class FakeDownload:
    """Stands for `snapshot_download`: copies a folder, as the dataset, into the local folder."""

    def __init__(self, dataset: Path) -> None:
        self.dataset = dataset
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **arguments: Any) -> None:
        self.calls.append(arguments)
        shutil.copytree(self.dataset, arguments["local_dir"], dirs_exist_ok=True)


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """The dataset's files: the answers."""
    return store_folder(tmp_path)


def mirrored(folder: Path, dataset: Path, api: FakeApi) -> Store:
    return Store(folder, "someone/answers", token="secret", api=api, download=FakeDownload(dataset))


def test_the_folder_is_downloaded_at_start(tmp_path: Path, dataset: Path) -> None:
    download = FakeDownload(dataset)
    store = Store(tmp_path / "local", "someone/answers", token="secret", api=FakeApi(), download=download)
    assert download.calls == [
        {"repo_id": "someone/answers", "repo_type": "dataset", "local_dir": tmp_path / "local", "token": "secret"}
    ]
    assert store.tasks() == ["colophons"]


def test_runs_removed_from_the_dataset_are_gone_after_a_restart(tmp_path: Path, dataset: Path) -> None:
    local = tmp_path / "local"
    service = Service(mirrored(local, dataset, FakeApi()), CLOSES, now=Clock())
    service.submit(body(), "test")
    assert len(service.store.runs("colophons")) == 1
    # The dataset never got the run: a restart doesn't keep it.
    assert mirrored(local, dataset, FakeApi()).runs("colophons") == []


def wait_until(condition: Any) -> None:
    for _ in range(500):
        if condition():
            return
        time.sleep(0.01)


def test_a_run_is_uploaded_at_once(tmp_path: Path, dataset: Path) -> None:
    api = FakeApi()
    service = Service(mirrored(tmp_path / "local", dataset, api), CLOSES, now=Clock(), generator=random.Random(0))
    with TestClient(create_app(service=service)) as client:
        run = client.post("/api/submit", json=body()).json()["run"]
        wait_until(lambda: api.uploads)
    path = f"submissions/colophons/20261207T101530Z-{run}.json"
    assert api.uploads == [
        {
            "repo_id": "someone/answers",
            "repo_type": "dataset",
            "commit_message": f"Run {run} of Scriptorium on colophons",
            "files": {path: str(tmp_path / "local" / path)},
        }
    ]
    assert service.store.pending == []


def test_a_submission_is_answered_without_waiting_for_its_upload(tmp_path: Path, dataset: Path) -> None:
    api = FakeApi()
    api.released.clear()
    service = Service(mirrored(tmp_path / "local", dataset, api), CLOSES, now=Clock())
    with TestClient(create_app(service=service)) as client:
        assert client.post("/api/submit", json=body()).status_code == 200
        assert client.get("/health").json()["pending"] == 1
        api.released.set()
        wait_until(lambda: not service.store.pending)
    assert len(api.uploads) == 1


def test_the_runs_waiting_go_in_one_commit_and_a_failed_one_is_kept(tmp_path: Path, dataset: Path) -> None:
    api = FakeApi(failures=1)
    clock = Clock()
    service = Service(mirrored(tmp_path / "local", dataset, api), CLOSES, now=clock, generator=random.Random(0))
    client = TestClient(create_app(service=service))  # outside `with`, the uploader doesn't run
    first = client.post("/api/submit", json=body()).json()["run"]
    clock.advance()
    second = client.post("/api/submit", json=body(team="Another team")).json()["run"]
    assert client.get("/health").json()["pending"] == 2
    assert service.store.upload_pending() == 2
    assert client.get("/health").json()["pending"] == 2
    assert service.store.upload_pending() == 0
    assert client.get("/health").json()["pending"] == 0
    ((commit),) = api.uploads
    assert (
        commit["commit_message"]
        == f"Run {first} of Scriptorium on colophons; Run {second} of Another team on colophons"
    )
    assert len(commit["files"]) == 2


def test_the_runs_waiting_are_uploaded_when_the_service_stops(
    tmp_path: Path, dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(space, "UPLOAD_INTERVAL", 3600)
    api = FakeApi(failures=1)
    service = Service(mirrored(tmp_path / "local", dataset, api), CLOSES, now=Clock())
    with TestClient(create_app(service=service)) as client:
        client.post("/api/submit", json=body())
        wait_until(lambda: api.attempts)
        assert service.store.pending
    assert service.store.pending == []
    assert len(api.uploads) == 1


def test_the_uploads_waiting_are_tried_again_in_the_background(
    tmp_path: Path, dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(space, "UPLOAD_INTERVAL", 0.01)
    api = FakeApi(failures=1)
    service = Service(mirrored(tmp_path / "local", dataset, api), CLOSES, now=Clock())
    with TestClient(create_app(service=service)) as client:
        client.post("/api/submit", json=body())
        for _ in range(500):
            if not service.store.pending:
                break
            time.sleep(0.01)
    assert service.store.pending == []
    assert len(api.uploads) == 1


def test_a_local_store_uploads_nothing(tmp_path: Path, dataset: Path) -> None:
    store = Store(dataset)
    service = Service(store, CLOSES, now=Clock())
    service.submit(body(), "test")
    assert store.pending == []
    assert store.upload_pending() == 0
    assert len(store.runs("colophons")) == 1
