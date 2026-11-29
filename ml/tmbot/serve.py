"""Serves a trained model so the game server can let it play.

    python -m tmbot.serve models/exp-1 --port 8765

Then start the game server with `TMBOT_URL=http://127.0.0.1:8765`. Any player whose name starts
with "tmbot" is played by the model (see src/server/bots/BotDriver.ts).

Protocol: `POST /decide` with `{"decision": {...}}`, the same decision objects the harness emits
with a compact observation, answered with `{"choice": n}`. `GET /health` answers `{"ok": true}`.
The server only listens on the loopback interface.
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import mlx.core as mx

from tmbot.play import ModelPolicy, model_policy

MAX_BODY = 4 * 1024 * 1024


def make_handler(policy: ModelPolicy) -> type[BaseHTTPRequestHandler]:
    local = threading.local()

    def stream() -> mx.Stream:
        """An MLX stream for the calling thread: MLX streams cannot cross threads."""
        if not hasattr(local, "stream"):
            local.stream = mx.new_stream(mx.default_device())
        return local.stream

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802 (http.server naming)
            if self.path == "/health":
                self._reply(200, {"ok": True})
            else:
                self._reply(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/decide":
                self._reply(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY:
                self._reply(413, {"error": "missing or oversized body"})
                return
            try:
                decision = json.loads(self.rfile.read(length))["decision"]
                if not decision.get("choices") or decision.get("observation") is None:
                    raise ValueError("decision needs choices and an observation")
                with mx.stream(stream()):
                    choice = policy(decision)
            except Exception as error:  # A bad request must not stop the server.
                self._reply(400, {"error": str(error)})
                return
            self._reply(200, {"choice": choice})

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return Handler


def serve(model_dir: Path, port: int, host: str = "127.0.0.1") -> HTTPServer:
    """Creates the server; call `serve_forever()` on the result."""
    policy = model_policy(model_dir)
    mx.eval(policy.model.parameters())
    return HTTPServer((host, port), make_handler(policy))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    mx.set_default_device(mx.cpu if args.device == "cpu" else mx.gpu)
    server = serve(args.model, args.port)
    print(f"serving {args.model} on http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
