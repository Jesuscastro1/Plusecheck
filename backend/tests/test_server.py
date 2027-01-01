import http.client
import json
import logging
import sqlite3
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from threading import Thread

from app.monitor import Monitor
from app.server import handler

TOKEN = "c" * 64


@contextmanager
def running(monitor):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler(monitor)) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def request(port, method, path, body=None, token=TOKEN):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}
    try:
        connection.request(method, path, body, headers)
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


def test_unexpected_errors_are_logged_without_private_data(caplog, monkeypatch):
    monitor = Monitor(sqlite3.connect(":memory:", check_same_thread=False))

    def broken(*_):
        raise RuntimeError("broken step")

    monkeypatch.setattr(monitor, "route", broken)
    with caplog.at_level(logging.INFO, logger="app.server"), running(monitor) as port:
        status, reply = request(port, "POST", "/api/machines", json.dumps({"model": "private"}))
    assert (status, reply) == (500, {"error": "Local processing failed"})
    assert "RuntimeError: broken step" in caplog.text
    assert "POST /api/machines" in caplog.text
    assert TOKEN not in caplog.text and "private" not in caplog.text
