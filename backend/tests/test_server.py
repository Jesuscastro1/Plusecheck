import http.client
import json
import logging
import socket
import sqlite3
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
from threading import Thread

import app.server as server_module
import pytest
from app.monitor import Monitor
from app.server import LocalServer, handler

TOKEN = "c" * 64


@contextmanager
def running(monitor):
    with LocalServer(("127.0.0.1", 0), handler(monitor)) as server:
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


def test_bad_token_is_rejected_before_the_body_is_read():
    monitor = Monitor(sqlite3.connect(":memory:", check_same_thread=False))
    with running(monitor) as port, socket.create_connection(("127.0.0.1", port), 5) as client:
        client.sendall(
            f"POST /api/machines HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            "Authorization: Bearer short\r\nContent-Type: application/json\r\n"
            "Content-Length: 100000000\r\n\r\n".encode()
        )
        # No body was sent, so a server that waits for it would hit this timeout.
        assert b" 403 " in client.recv(1024)


def test_second_server_cannot_share_the_port():
    with LocalServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as first:
        with pytest.raises(OSError):
            LocalServer(("127.0.0.1", first.server_port), BaseHTTPRequestHandler)


def test_startup_prints_host_reminder_and_reports_busy_port(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(server_module, "ROOT", tmp_path)
    monkeypatch.setattr(LocalServer, "__init__", lambda *_: None)
    monkeypatch.setattr(LocalServer, "serve_forever", lambda _: None)
    monkeypatch.setattr(LocalServer, "server_close", lambda _: None)
    server_module.main()
    assert "loud VM" in capsys.readouterr().out

    def busy(*_):
        raise OSError("in use")

    monkeypatch.setattr(LocalServer, "__init__", busy)
    with pytest.raises(SystemExit, match="8765"):
        server_module.main()
