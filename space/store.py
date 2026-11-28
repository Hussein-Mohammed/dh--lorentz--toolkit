"""The Space's runs and answers, in a local folder mirrored to a private Hugging Face dataset when one is given.

The folder holds `answers/<task>/test.jsonl`, the test answers, and `submissions/<task>/<UTC time>-<run>.json`, one
file per run: its task, team, name, description, time, the client's toolkit version, the full score and the
predictions. With a dataset, the folder is downloaded at start (the dataset is the record: what the folder held of it
before is cleared, so that runs removed from the dataset are gone) and each new run uploaded at once; a run whose
upload fails is kept, and `upload_pending` tries it again.
"""

import json
import logging
import shutil
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download

from lorentz_toolkit.tasks import TASKS

logger = logging.getLogger(__name__)


class Store:
    def __init__(
        self,
        folder: str | Path,
        dataset: str = "",
        token: str | None = None,
        api: Any = None,
        download: Callable[..., Any] = snapshot_download,
    ) -> None:
        """`api` and `download` stand for `HfApi` and `snapshot_download`, for the tests."""
        self.folder = Path(folder)
        self.dataset = dataset
        self.api = api if api is not None or not dataset else HfApi(token=token)
        self.pending: list[tuple[str, str]] = []  # the runs' files waiting for upload, with their commit messages
        self._pending_lock = threading.Lock()
        self._upload_lock = threading.Lock()  # one upload at a time
        if dataset:
            for name in ("answers", "submissions"):
                shutil.rmtree(self.folder / name, ignore_errors=True)
            download(repo_id=dataset, repo_type="dataset", local_dir=self.folder, token=token)
        self.folder.mkdir(parents=True, exist_ok=True)

    def tasks(self) -> list[str]:
        """The toolkit's tasks whose answers the store has."""
        return [name for name in TASKS if self.answers_file(name).is_file()]

    def answers_file(self, task: str) -> Path:
        return self.folder / "answers" / task / "test.jsonl"

    def runs(self, task: str) -> list[dict[str, Any]]:
        """The task's stored runs, in the order they came."""
        files = sorted((self.folder / "submissions" / task).glob("*.json"))
        runs = [json.loads(path.read_text(encoding="utf-8")) for path in files]
        return sorted(runs, key=lambda run: datetime.fromisoformat(run["time"]))

    def save(self, run: dict[str, Any]) -> Path:
        """Writes the run's file, and returns it."""
        stamp = datetime.fromisoformat(run["time"]).strftime("%Y%m%dT%H%M%SZ")
        path = self.folder / "submissions" / run["task"] / f"{stamp}-{run['run']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(run, ensure_ascii=False) + "\n", encoding="utf-8")
        if self.dataset:
            with self._pending_lock:
                self.pending.append((path.relative_to(self.folder).as_posix(), _message(run)))
        return path

    def upload_pending(self) -> int:
        """Uploads the runs waiting, oldest first, until the Hub refuses one; gives how many are left."""
        with self._upload_lock:
            while True:
                with self._pending_lock:
                    if not self.pending:
                        return 0
                    path, message = self.pending[0]
                try:
                    self.api.upload_file(
                        path_or_fileobj=str(self.folder / path),
                        path_in_repo=path,
                        repo_id=self.dataset,
                        repo_type="dataset",
                        commit_message=message,
                    )
                except Exception as error:  # the Hub's errors vary; the run stays, to be tried again
                    with self._pending_lock:
                        logger.warning("Upload of %s failed (%s); %d runs waiting.", path, error, len(self.pending))
                        return len(self.pending)
                with self._pending_lock:
                    self.pending.pop(0)


def _message(run: dict[str, Any]) -> str:
    return f"Run {run['run']} of {run['team']} on {run['task']}"
