import random
import shutil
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
    """Stands for `HfApi`: records the uploads, and refuses the first `failures`."""

    def __init__(self, failures: int = 0) -> None:
        self.failures = failures
        self.uploads: list[dict[str, Any]] = []

    def upload_file(self, **arguments: Any) -> None:
        if self.failures:
            self.failures -= 1
            raise RuntimeError("429 Too Many Requests")
        self.uploads.append(arguments)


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


def test_a_run_is_uploaded_at_once(tmp_path: Path, dataset: Path) -> None:
    api = FakeApi()
    service = Service(mirrored(tmp_path / "local", dataset, api), CLOSES, now=Clock(), generator=random.Random(0))
    answer = service.submit(body(), "test")
    run = answer["run"]
    assert api.uploads == [
        {
            "path_or_fileobj": str(tmp_path / "local" / "submissions" / "colophons" / f"20261207T101530Z-{run}.json"),
            "path_in_repo": f"submissions/colophons/20261207T101530Z-{run}.json",
            "repo_id": "someone/answers",
            "repo_type": "dataset",
            "commit_message": f"Run {run} of Scriptorium on colophons",
        }
    ]
    assert service.store.pending == []


def test_a_failed_upload_is_kept_and_sent_on_the_next_try(tmp_path: Path, dataset: Path) -> None:
    api = FakeApi(failures=2)
    clock = Clock()
    service = Service(mirrored(tmp_path / "local", dataset, api), CLOSES, now=clock, generator=random.Random(0))
    with TestClient(create_app(service=service)) as client:
        first = client.post("/api/submit", json=body())
        assert first.status_code == 200
        assert client.get("/health").json()["pending"] == 1
        clock.advance()
        second = client.post("/api/submit", json=body(team="Another team"))
        assert second.status_code == 200
        assert client.get("/health").json()["pending"] == 2
        assert service.store.upload_pending() == 0
        assert client.get("/health").json()["pending"] == 0
    names = [upload["commit_message"] for upload in api.uploads]
    assert names == [
        f"Run {first.json()['run']} of Scriptorium on colophons",
        f"Run {second.json()['run']} of Another team on colophons",
    ]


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
