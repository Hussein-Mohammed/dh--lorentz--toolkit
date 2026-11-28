"""A stand-in for the scoring service: answers each request with the next of the given responses, and keeps what it
received."""

import json
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


@dataclass
class Stub:
    url: str
    responses: list[tuple[int, Any]]
    received: list[dict[str, Any]] = field(default_factory=list)


@contextmanager
def stub_service(*responses: tuple[int, Any]) -> Iterator[Stub]:
    """Serves `responses`, each `(status, JSON body)`, in turn on a free local port."""
    stub = Stub(url="", responses=list(responses))

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            stub.received.append({"path": self.path, "body": json.loads(self.rfile.read(length))})
            status, body = stub.responses.pop(0)
            data = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    stub.url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield stub
    finally:
        server.shutdown()
        server.server_close()


def free_port() -> int:
    """A local port no one listens on."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]
