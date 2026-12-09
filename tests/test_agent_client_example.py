"""Exercise the example against the real demo server over loopback."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_poll_rejects_completion_after_deadline(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    import agent_client

    now = 0

    def late_completion(request):
        nonlocal now
        now = 2
        return httpx.Response(200, json={"result": {"status": "completed"}})

    monkeypatch.setattr(agent_client, "time", SimpleNamespace(monotonic=lambda: now))
    with httpx.Client(base_url=agent_client.BASE, transport=httpx.MockTransport(late_completion)) as http:
        with pytest.raises(TimeoutError):
            agent_client.wait_for_task(http, "task", timeout=1)


def test_agent_client_accepts_and_declines(tmp_path):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    env = dict(os.environ, DEMO_PORT=str(port), TMPDIR=str(tmp_path))
    with (tmp_path / "server.log").open("wb") as log:
        server = subprocess.Popen(
            [sys.executable, str(EXAMPLES / "demo_server.py")],
            env=env,
            stdout=log,
            stderr=log,
        )
        try:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and server.poll() is None:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise AssertionError(f"demo server did not start (exit code: {server.poll()})")
            for decision, expected in (("approve", True), ("decline", False)):
                result = subprocess.run(
                    [sys.executable, str(EXAMPLES / "agent_client.py"), "MCP", "--decision", decision],
                    env=env,
                    text=True,
                    capture_output=True,
                    timeout=30,
                    check=True,
                )
                data = json.loads(result.stdout)
                assert data["approved"] is expected
                assert "MCP" in data["outline"]
                assert "Server asks: Publish this outline?" in result.stderr
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=5)


def fake_server(final_state):
    """A mock transport: one question, then final_state once the answer is sent."""
    answered = False

    def handle(request):
        nonlocal answered
        method = request.headers["Mcp-Method"]
        if method == "server/discover":
            result = {"capabilities": {}}
        elif method == "tools/call":
            result = {"resultType": "task", "taskId": "t1", "status": "working"}
        elif method == "tasks/update":
            answered = True
            result = {}
        elif answered:
            result = final_state
        else:
            question = {"method": "elicitation/create", "params": {"mode": "form", "message": "Publish?"}}
            result = {"status": "input_required", "inputRequests": {"q1": question}}
        return httpx.Response(200, json={"result": result})

    return httpx.MockTransport(handle)


@pytest.mark.parametrize(
    ("final_state", "message"),
    [
        ({"status": "cancelled"}, "stage=read result kind=status detail=cancelled"),
        (
            {"status": "failed", "error": {"code": -32603}},
            "stage=read result kind=status detail=failed code -32603",
        ),
        ({"status": "completed", "result": {"content": []}}, "stage=read result kind=result-shape"),
    ],
)
def test_agent_client_reports_failed_stage(monkeypatch, final_state, message):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    import agent_client

    with httpx.Client(base_url=agent_client.BASE, transport=fake_server(final_state)) as http:
        with pytest.raises(agent_client.StageError) as caught:
            agent_client.run(http, "MCP", approved=True)
    assert str(caught.value).startswith(message)


def test_agent_client_reports_invalid_demo_port_in_one_line(tmp_path):
    env = dict(os.environ, DEMO_PORT="abc", TMPDIR=str(tmp_path))
    result = subprocess.run(
        [sys.executable, str(EXAMPLES / "agent_client.py"), "MCP", "--decision", "approve"],
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert "Traceback" not in result.stderr
    assert result.stderr.splitlines() == [
        "error: stage=connect kind=config detail=DEMO_PORT is not a valid port"
    ]


def test_agent_client_reports_unreachable_server(tmp_path):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    env = dict(os.environ, DEMO_PORT=str(port), TMPDIR=str(tmp_path))
    result = subprocess.run(
        [sys.executable, str(EXAMPLES / "agent_client.py"), "MCP", "--decision", "approve"],
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.strip() == "error: stage=connect kind=transport detail=ConnectError"
