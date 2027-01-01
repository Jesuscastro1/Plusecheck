"""Serve the single-user research prototype only on loopback."""

import json
import logging
import os
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from .monitor import Monitor, dumps, valid_token

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
# Fifteen 8 MB base64 clips plus metadata and microphone settings.
MAX_BODY = 120_100_000
STATIC = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}


def handler(monitor: Monitor) -> type[BaseHTTPRequestHandler]:
    lock = Lock()

    class Local(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            # Request line and status only. Tokens and bodies must never be logged.
            logger.info("%s", ascii(format % args))

        def reply(self, status: int, value: object, mime: str = "application/json") -> None:
            data = value if isinstance(value, bytes) else dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self' 'unsafe-inline'; media-src 'self' blob:; "
                "img-src 'self' data: blob:; frame-ancestors 'none'; base-uri 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def dispatch(self) -> None:
            self.connection.settimeout(15)
            addr = f"127.0.0.1:{self.connection.getsockname()[1]}"
            if (
                self.headers.get("Host") != addr
                or self.headers.get("Origin", f"http://{addr}") != f"http://{addr}"
            ):
                raise PermissionError
            if self.command == "GET" and self.path in STATIC:
                name, mime = STATIC[self.path]
                self.reply(
                    200, (ROOT / "frontend/v4" / name).read_bytes(), mime + "; charset=utf-8"
                )
                return
            if not self.path.startswith("/api/"):
                raise LookupError
            auth = self.headers.get("Authorization", "")
            if not auth.startswith("Bearer ") or not valid_token(auth[7:]):
                raise PermissionError  # Reject before reading the body.
            b = {}
            if self.command == "POST":
                length = int(self.headers.get("Content-Length", "0"))
                if (
                    not 0 < length <= MAX_BODY
                    or self.headers.get_content_type() != "application/json"
                ):
                    raise ValueError("Expected bounded JSON")
                b = json.loads(self.rfile.read(length))
                if not isinstance(b, dict):
                    raise ValueError("Expected a JSON object")
            with lock:
                value = monitor.handle(auth[7:], self.command, self.path[5:], b)
            self.reply(200, value, "audio/wav" if isinstance(value, bytes) else "application/json")

        def do_GET(self) -> None:
            try:
                self.dispatch()
            except PermissionError:
                self.reply(403, {"error": "Local access required"})
            except LookupError:
                self.reply(404, {"error": "Resource unavailable"})
            except (ValueError, RecursionError) as e:
                self.reply(400, {"error": str(e)[:240]})
            except (ConnectionError, TimeoutError):
                return
            except Exception:
                logger.exception("Unexpected error handling %s %s", self.command, ascii(self.path))
                self.reply(500, {"error": "Local processing failed"})

        do_POST = do_GET
        do_DELETE = do_GET

    return Local


class LocalServer(ThreadingHTTPServer):
    # Windows lets a second server share the port when reuse is on. Elsewhere reuse only
    # permits a quick restart.
    allow_reuse_address = os.name != "nt"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    path = ROOT / ".cache" / "monitor.sqlite3"
    path.parent.mkdir(exist_ok=True)
    db = sqlite3.connect(path, check_same_thread=False)
    try:
        monitor = Monitor(db, int(os.getenv("PULSECHECK_RETENTION_DAYS", "30")))
        try:
            server = LocalServer(("127.0.0.1", 8765), handler(monitor))
        except OSError as error:
            raise SystemExit(f"Could not open port 8765. Is PulseCheck running? {error}") from error
        with server:
            print(
                "Reminder: the target host is a loud VM. Record on the client device near the "
                "machine. Background noise can invalidate comparisons. Host capability and "
                "HTTPS still need validation.",
                flush=True,
            )
            print("PulseCheck research prototype http://127.0.0.1:8765/", flush=True)
            server.serve_forever()
    finally:
        db.close()


if __name__ == "__main__":
    main()
