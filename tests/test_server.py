"""End-to-end tests for ExtensionServer.

Almost every test sends real HTTP requests to the ASGI app (httpx.ASGITransport, inside the app's
lifespan) and checks the raw JSON and the HTTP status. One test runs a real uvicorn server.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import inspect
import itertools
import json
import logging
import os
import socket
import sqlite3
import stat
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypedDict

import anyio
import httpx
import mcp_types
import pytest
from langgraph.graph import END, START, StateGraph
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.transport_security import TransportSecuritySettings
from mcp.shared.exceptions import MCPError
from mcp.shared.inbound import encode_header_value
from pydantic import AnyHttpUrl, AnyUrl, HttpUrl
from pydantic_core import MultiHostUrl, Url

from mcp_extensions_kit import server as server_module
from mcp_extensions_kit.contracts import FILES, SKILLS, TASKS
from mcp_extensions_kit.elicitation import FormRequest, UrlRequest
from mcp_extensions_kit.files import FileInputError, FileSpec, OutputFile
from mcp_extensions_kit.graph import ask_user
from mcp_extensions_kit.server import ExtensionServer, ToolOutput

PV = "2026-07-28"
LEGACY = "2025-11-25"
PORT = 8123
BASE = f"http://127.0.0.1:{PORT}"
KEYS = [bytes(range(32))]
SECRET = "SECRET-MARKER-9f3a71"
FULL = {
    "elicitation": {"form": {}, "url": {}},
    "extensions": {TASKS: {}, FILES: {"upload": {}, "download": {}}},
}
GENERIC = "might have done part of its work"
CALLS = "io.modelcontextprotocol/clientCapabilities"
CONFIRM = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
NAME_FORM = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
OBJ = {"type": "object", "properties": {"item": {"type": "string"}}, "required": ["item"]}


# --- Helpers ----------------------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = time.time()

    def __call__(self) -> float:
        return self.now


def watch_logs(caplog) -> None:
    """The kit's loggers at DEBUG. Third-party DEBUG logs (aiosqlite logs SQL parameters) are not ours."""
    caplog.set_level(logging.INFO)
    caplog.set_level(logging.DEBUG, logger="mcp_extensions_kit")


def accept(**content: Any) -> dict[str, Any]:
    return {"action": "accept", "content": content or {"ok": True}}


def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def tamper(token: str) -> str:
    i = len(token) // 2
    return token[:i] + ("A" if token[i] != "A" else "B") + token[i + 1 :]


class Rpc:
    """Sends correct 2026-07-28 envelopes and headers."""

    def __init__(self, http: httpx.AsyncClient, caps: dict[str, Any] | None = None, token: str | None = None):
        self.http, self.caps, self.token = http, FULL if caps is None else caps, token
        self.ids = itertools.count(1)

    def as_(self, *, caps: dict[str, Any] | None = None, token: str | None = None) -> Rpc:
        return Rpc(self.http, self.caps if caps is None else caps, token)

    async def send(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        name: str | None = None,
        caps: dict[str, Any] | None = None,
        version: str = PV,
        headers: dict[str, str | None] | None = None,
        extra: list[tuple[str, str]] | None = None,
    ) -> httpx.Response:
        body = dict(params or {})
        body["_meta"] = {
            "io.modelcontextprotocol/protocolVersion": version,
            "io.modelcontextprotocol/clientInfo": {"name": "test", "version": "0"},
            CALLS: self.caps if caps is None else caps,
        }
        hdr: dict[str, str | None] = {
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": version,
            "Mcp-Method": method,
        }
        if name is not None:
            hdr["Mcp-Name"] = encode_header_value(name)
        if self.token:
            hdr["Authorization"] = f"Bearer {self.token}"
        hdr.update(headers or {})
        raw = [(k, v) for k, v in hdr.items() if v is not None] + (extra or [])
        payload = {"jsonrpc": "2.0", "id": next(self.ids), "method": method, "params": body}
        return await self.http.post("/mcp", json=payload, headers=raw)

    async def tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        state: str | None = None,
        answers: dict[str, Any] | None = None,
        **kw: Any,
    ) -> httpx.Response:
        params: dict[str, Any] = {"name": name, "arguments": arguments if arguments is not None else {}}
        if state is not None:
            params["requestState"] = state
        if answers is not None:
            params["inputResponses"] = answers
        return await self.send("tools/call", params, name=name, **kw)

    async def ok(self, name: str, arguments: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
        r = await self.tool(name, arguments, **kw)
        assert r.status_code == 200, r.text
        return r.json()["result"]

    async def task(self, method: str, task_id: str, **extra: Any) -> httpx.Response:
        return await self.send(method, {"taskId": task_id, **extra}, name=task_id)


def error(r: httpx.Response) -> dict[str, Any]:
    return r.json()["error"]


def text(result: dict[str, Any]) -> str:
    return result["content"][0]["text"]


def assert_core_result(result: dict[str, Any]) -> None:
    """The result is a valid core CallToolResult."""
    assert result["resultType"] == "complete"
    mcp_types.CallToolResult.model_validate(result, by_name=False)


class Fx(SimpleNamespace):
    """What the test tools did. Shared by "restarted" servers."""


def new_fx() -> Fx:
    return Fx(
        started=[], before_once=[], effects=[], runs=[], leaked=[], counter=itertools.count(),
        slow_started=threading.Event(), slow_cancelled=threading.Event(),
    )  # fmt: skip


class GState(TypedDict, total=False):
    topic: str
    name: str
    done: str


def build(
    tmp_path: Path,
    *,
    clock: Any = time.time,
    skills: Path | None = None,
    fx: Fx | None = None,
    data: str = "data",
    public: str = BASE,
    graphs: bool = True,
    plain: bool = True,
) -> tuple[ExtensionServer, Fx]:
    fx = fx or new_fx()
    server = ExtensionServer(
        "test-server", keys=KEYS, data_dir=tmp_path / data, public_url=public, skills_dir=skills, clock=clock
    )
    if plain:
        register_plain(server, fx)
    if graphs:
        register_graphs(server, fx)
    return server, fx


def schema(**props: Any) -> dict[str, Any]:
    return {"type": "object", "properties": props, "additionalProperties": False}


def register_plain(srv: ExtensionServer, fx: Fx) -> None:
    @srv.tool("echo", description="Echo", input_schema={
        "type": "object", "properties": {"msg": {"type": "string", "maxLength": 20}}, "required": ["msg"],
        "additionalProperties": False,
    })  # fmt: skip
    async def echo(call):
        return ToolOutput(text="echo:" + call.arguments["msg"], structured={"n": 1})

    @srv.tool("plain_str", description="Returns a str", input_schema=schema())
    async def plain_str(call):
        return "just text"

    @srv.tool("boom", description="Raises", input_schema=schema())
    async def boom(call):
        raise RuntimeError(SECRET)

    @srv.tool("mcp_error", description="Raises MCPError", input_schema=schema())
    async def mcp_error(call):
        raise MCPError(-32602, SECRET)

    @srv.tool("file_error", description="Raises FileInputError", input_schema=schema())
    async def file_error(call):
        raise FileInputError("File argument 'x': invalid size.")

    @srv.tool("bad_return", description="Returns a number", input_schema=schema())
    async def bad_return(call):
        return 42

    @srv.tool("nan_out", description="NaN", input_schema=schema())
    async def nan_out(call):
        return ToolOutput(text="x", structured={"v": float("nan")})

    @srv.tool("tuple_out", description="tuple", input_schema=schema())
    async def tuple_out(call):
        return ToolOutput(text="x", structured={"v": (1, 2)})

    @srv.tool("list_out", description="list", input_schema=schema())
    async def list_out(call):
        return ToolOutput(text="x", structured=[1, 2, 3])

    @srv.tool("bytes_text", description="text is bytes", input_schema=schema())
    async def bytes_text(call):
        return ToolOutput(text=b"x")  # type: ignore[arg-type]

    @srv.tool("report", description="Returns a file", input_schema=schema(fail=schema()))
    async def report(call):
        return ToolOutput(text="Report ready.", files=[OutputFile("r.txt", "text/plain", b"hello report")])

    @srv.tool("report_error", description="Error with a file", input_schema=schema())
    async def report_error(call):
        return ToolOutput(text="Bad.", is_error=True, files=[OutputFile("r.txt", "text/plain", b"x")])

    @srv.tool("report_badfile", description="Invalid output file", input_schema=schema())
    async def report_badfile(call):
        return ToolOutput(text="x", files=[OutputFile("../x", "text/plain", b"x")])

    @srv.tool("slow", description="Sleeps", input_schema=schema())
    async def slow(call):
        fx.slow_started.set()
        try:
            await anyio.sleep(30)
        except BaseException:
            fx.slow_cancelled.set()
            raise
        return "late"

    @srv.tool("approve", description="Asks first", input_schema=OBJ)
    async def approve(call):
        item = call.arguments["item"]
        fx.started.append(item)
        answer = call.ask("confirm", FormRequest(f"Delete {item}?", CONFIRM))
        if not (answer.accepted and answer.content["ok"]):
            return "declined" if answer.action == "decline" else "cancelled"
        fx.before_once.append(item)
        await call.once()
        fx.effects.append(item)
        return "deleted"

    @srv.tool("approve2", description="Same as approve, other tool", input_schema=OBJ)
    async def approve2(call):
        answer = call.ask("confirm", FormRequest("Delete?", CONFIRM))
        await call.once()
        fx.effects.append("approve2")
        return "deleted" if answer.accepted else "no"

    @srv.tool("two_rounds", description="Two questions", input_schema=schema())
    async def two_rounds(call):
        first = call.ask("first", FormRequest("First?", NAME_FORM))
        second = call.ask("second", FormRequest("Second?", NAME_FORM))
        await call.once()
        fx.effects.append((first.content["name"], second.content["name"]))
        return "both"

    @srv.tool("url_ask", description="URL mode", input_schema=schema())
    async def url_ask(call):
        answer = call.ask("pay", UrlRequest("Pay here", "https://pay.example.com/start"))
        await call.once()
        fx.effects.append(answer.action)
        return "paid"

    @srv.tool("drift", description="The question changes between runs", input_schema=schema())
    async def drift(call):
        n = next(fx.counter)
        answer = call.ask("confirm", FormRequest(f"Question number {n}?", CONFIRM))
        await call.once()
        fx.effects.append((n, answer.content["ok"]))
        return f"answered {n}"

    @srv.tool("swallow_exception", description="except Exception", input_schema=schema())
    async def swallow_exception(call):
        fx.started.append("swallow_exception")
        try:
            answer = call.ask("confirm", FormRequest("Go?", CONFIRM))
        except Exception:
            return "swallowed"
        try:
            await call.once()
        except Exception:
            return "once swallowed"
        fx.effects.append(answer.action)
        return "ran"

    @srv.tool("swallow_base", description="except BaseException", input_schema=schema())
    async def swallow_base(call):
        try:
            call.ask("confirm", FormRequest("Go?", CONFIRM))
        except BaseException:
            pass
        try:
            await call.once()
        except BaseException:
            pass
        return "carried on"

    @srv.tool("swallow_then_raise", description="swallow and raise another", input_schema=schema())
    async def swallow_then_raise(call):
        try:
            call.ask("confirm", FormRequest("Go?", CONFIRM))
        except BaseException:
            raise ValueError(SECRET) from None

    @srv.tool("once_swallow", description="swallows a failed once()", input_schema=OBJ)
    async def once_swallow(call):
        call.ask("confirm", FormRequest("Go?", CONFIRM))
        try:
            await call.once()
        except BaseException:
            pass
        fx.effects.append("once_swallow")
        return "carried on"

    @srv.tool("group_ask", description="ask inside a task group", input_schema=schema())
    async def group_ask(call):
        async def child():
            call.ask("confirm", FormRequest("Go?", CONFIRM))

        async with anyio.create_task_group() as tg:
            tg.start_soon(child)
        return "unreachable"

    @srv.tool("leaky", description="ask from a task that outlives the run", input_schema=schema())
    async def leaky(call):
        import asyncio

        async def late():
            await asyncio.sleep(0.2)
            try:
                call.ask("late", FormRequest("Late?", CONFIRM))
            except BaseException as exc:
                fx.leaked.append(type(exc).__name__)
            try:
                await call.once()
            except BaseException as exc:
                fx.leaked.append(type(exc).__name__)

        fx.leaked_task = asyncio.get_running_loop().create_task(late())
        return "leaky done"

    @srv.tool("bad_key", description="invalid key", input_schema=OBJ)
    async def bad_key(call):
        keys = {"empty": "", "long": "k" * 500, "number": 5, "none": None}
        call.ask(keys[call.arguments["item"]], FormRequest("x", CONFIRM))
        return "x"

    @srv.tool("same_key_twice", description="same key, different request", input_schema=schema())
    async def same_key_twice(call):
        call.ask("k", FormRequest("one", CONFIRM))
        call.ask("k", FormRequest("two", CONFIRM))
        return "x"

    @srv.tool("same_key_same", description="same key, same request", input_schema=schema())
    async def same_key_same(call):
        a = call.ask("k", FormRequest("one", CONFIRM))
        b = call.ask("k", FormRequest("one", CONFIRM))
        await call.once()
        fx.effects.append((a.action, b.action))
        return "same"

    @srv.tool("ask_after_once", description="ask after once", input_schema=schema())
    async def ask_after_once(call):
        call.ask("a", FormRequest("one", CONFIRM))
        await call.once()
        call.ask("b", FormRequest("two", CONFIRM))
        return "x"

    @srv.tool("once_then_ask_first", description="once on the first call, then ask", input_schema=schema())
    async def once_then_ask_first(call):
        await call.once()
        fx.effects.append("before question")
        call.ask("b", FormRequest("two", CONFIRM))
        return "x"

    @srv.tool("once_twice", description="calls once() twice", input_schema=schema())
    async def once_twice(call):
        call.ask("a", FormRequest("one", CONFIRM))
        await call.once()
        await call.once()
        fx.effects.append("twice")
        return "ok"

    @srv.tool("never_asks", description="calls once() without asking", input_schema=schema())
    async def never_asks(call):
        await call.once()
        fx.effects.append("never_asks")
        return "ok"

    @srv.tool("many_rounds", description="asks until told to stop", input_schema=schema())
    async def many_rounds(call):
        i = 0
        while True:
            call.ask(f"q{i}", FormRequest("More?", CONFIRM))
            i += 1

    @srv.tool("big_question", description="state too large", input_schema=schema())
    async def big_question(call):
        props = {f"p{i}": {"type": "string", "description": "d" * 300} for i in range(150)}
        call.ask("big", FormRequest("Big?", {"type": "object", "properties": props}))
        return "x"


def register_graphs(srv: ExtensionServer, fx: Fx) -> None:
    def node_a(state):
        fx.runs.append("a")
        return {"topic": state["topic"].upper()}

    def node_b(state):
        fx.runs.append("b")
        answer = ask_user(FormRequest("Name?", NAME_FORM))
        fx.runs.append("b-after")
        return {"name": answer.content["name"] if answer.accepted else "nobody"}

    def node_c(state):
        fx.runs.append("c")
        return {"done": f"{state['topic']}-{state['name']}"}

    def make() -> StateGraph:
        builder = StateGraph(GState)
        for name, fn in (("a", node_a), ("b", node_b), ("c", node_c)):
            builder.add_node(name, fn)
        builder.add_edge(START, "a")
        builder.add_edge("a", "b")
        builder.add_edge("b", "c")
        builder.add_edge("c", END)
        return builder

    topic = {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]}
    srv.graph_tool("plan", make(), description="Task graph", input_schema=topic)
    srv.graph_tool("plan_inline", make(), description="Inline graph", input_schema=topic, task=False)

    def boom_node(state):
        fx.runs.append("boom")
        raise RuntimeError(SECRET)

    builder = StateGraph(GState)
    builder.add_node("boom", boom_node)
    builder.add_edge(START, "boom")
    builder.add_edge("boom", END)
    srv.graph_tool("plan_boom", builder, description="Fails", input_schema=topic, task=False)

    def late_fail(state):
        fx.runs.append("late-fail")
        raise RuntimeError(SECRET)

    builder = StateGraph(GState)
    builder.add_node("a", node_a)
    builder.add_node("b", node_b)
    builder.add_node("late", late_fail)
    builder.add_edge(START, "a")
    builder.add_edge("a", "b")
    builder.add_edge("b", "late")
    builder.add_edge("late", END)
    srv.graph_tool(
        "plan_late_fail", builder, description="Fails after the answer", input_schema=topic, task=False
    )

    def quick(state):
        return {"done": "quick"}

    builder = StateGraph(GState)
    builder.add_node("quick", quick)
    builder.add_edge(START, "quick")
    builder.add_edge("quick", END)
    srv.graph_tool("plan_quick", builder, description="No question", input_schema=topic, task=False)


@asynccontextmanager
async def serving(
    server: ExtensionServer,
    *,
    base: str = BASE,
    token: str | None = None,
    caps: dict[str, Any] | None = None,
    **app_kwargs: Any,
) -> AsyncIterator[Rpc]:
    app = server.asgi_app(**app_kwargs)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=base) as http:
            rpc = Rpc(http, caps, token)
            rpc.app = app  # type: ignore[attr-defined]
            yield rpc


async def poll(rpc: Rpc, task_id: str, status: str, timeout: float = 15) -> dict[str, Any]:  # noqa: ASYNC109
    with anyio.fail_after(timeout):
        while True:
            r = await rpc.task("tasks/get", task_id)
            assert r.status_code == 200, r.text
            result = r.json()["result"]
            if result["status"] == status:
                return result
            await anyio.sleep(0.05)


def question_key(result: dict[str, Any]) -> str:
    assert result["resultType"] == "input_required", result
    return next(iter(result["inputRequests"]))


# --- Setup validation -----------------------------------------------------------------------------


def mk(tmp_path: Path, **kw: Any) -> ExtensionServer:
    return ExtensionServer("s", keys=KEYS, data_dir=tmp_path / "d", public_url=BASE, **kw)


def test_constructor_creates_private_data_dir_and_opens_nothing(tmp_path):
    (tmp_path / "d").mkdir(mode=0o755)
    server = mk(tmp_path)
    assert stat.S_IMODE(os.stat(tmp_path / "d").st_mode) == 0o700
    server.asgi_app()
    names = {p.name for p in (tmp_path / "d").iterdir()}
    assert names <= {"files"}  # no tasks.db, no checkpoints.db before the app starts
    assert stat.S_IMODE(os.stat(tmp_path / "d" / "files").st_mode) == 0o700


@pytest.mark.parametrize(
    "kwargs",
    [
        {"public_url": "ftp://x"},
        {"public_url": "http://example.com"},
        {"public_url": "https://u:p@example.com"},
        {"public_url": "not a url"},
        {"keys": []},
        {"keys": [b"short"]},
        {"name": ""},
    ],
)
def test_constructor_rejects_bad_input(tmp_path, kwargs):
    args = {"name": "s", "keys": KEYS, "data_dir": tmp_path / "d", "public_url": BASE} | kwargs
    with pytest.raises(ValueError):
        ExtensionServer(args.pop("name"), **args)


@pytest.mark.parametrize("name", ["", "a b", "a,b", "x" * 129, "naïve", "a/b"])
def test_tool_names_follow_mcp_rules(tmp_path, name):
    server = mk(tmp_path)
    with pytest.raises(ValueError):

        @server.tool(name, description="d", input_schema=schema())
        async def h(call):
            return "x"


def test_tool_names_are_unique_across_kinds(tmp_path):
    server, _ = build(tmp_path)
    with pytest.raises(ValueError):

        @server.tool("echo", description="d", input_schema=schema())
        async def h(call):
            return "x"

    with pytest.raises(ValueError):
        server.graph_tool("echo", StateGraph(GState), description="d", input_schema=schema())


@pytest.mark.parametrize(
    "bad",
    [
        {"type": "string"},
        {"properties": {}},
        {"type": "object", "properties": {"a": {"type": "nonsense"}}},
        {"type": "object", "properties": {"a": {"$ref": "https://evil.example/s.json"}}},
        {"type": "object", "properties": {"a": {"$ref": "file:///etc/passwd"}}},
        {"type": "object", "properties": {"a": {"$ref": "other.json#/x"}}},
        {"type": "object", "properties": {"a": {"$dynamicRef": "https://evil.example/s.json"}}},
        {"type": "object", "$defs": {"x": {"$ref": "http://evil.example/y"}}, "properties": {}},
        {"type": "object", "properties": {"a": {"allOf": [{"$ref": "http://evil.example/y"}]}}},
        {"type": "object", "properties": {"a": {"$ref": "#/$defs/missing"}}},
        {"type": "object", "$id": "https://evil.example/root", "properties": {}},
        {"type": "object", "$schema": "http://json-schema.org/draft-07/schema#", "properties": {}},
        {"type": "object", "properties": {"a": {"$ref": 5}}},
    ],
)
def test_input_schema_is_validated(tmp_path, bad):
    server = mk(tmp_path)
    with pytest.raises(ValueError):

        @server.tool("t", description="d", input_schema=bad)
        async def h(call):
            return "x"


def test_local_refs_work_and_no_network_is_used(tmp_path, monkeypatch):
    import socket as socket_module

    def no_network(*a, **k):
        raise AssertionError("network used")

    monkeypatch.setattr(socket_module.socket, "connect", no_network)
    server = mk(tmp_path)

    @server.tool("t", description="d", input_schema={
        "type": "object",
        "$defs": {"name": {"type": "string", "maxLength": 3}},
        "properties": {"a": {"$ref": "#/$defs/name"}, "ref": {"type": "string"}},
    })  # fmt: skip
    async def h(call):
        return "x"

    async def main():
        async with serving(server) as rpc:
            assert (await rpc.ok("t", {"a": "abc"}))["isError"] is False
            bad = await rpc.ok("t", {"a": "abcdef"})
            assert bad["isError"] is True and "/a" in text(bad) and "abcdef" not in text(bad)

    anyio.run(main)


def test_schemas_are_deep_copied(tmp_path):
    server = mk(tmp_path)
    original = {"type": "object", "properties": {"a": {"type": "string"}}}

    @server.tool("t", description="d", input_schema=original)
    async def h(call):
        return "x"

    original["properties"]["a"]["type"] = "integer"
    original["properties"]["b"] = {}

    async def main():
        async with serving(server) as rpc:
            tools = (await rpc.send("tools/list")).json()["result"]["tools"]
            assert tools[0]["inputSchema"]["properties"] == {"a": {"type": "string"}}
            assert (await rpc.ok("t", {"a": "str"}))["isError"] is False
            # The listing hands out copies too.
            tools[0]["inputSchema"]["properties"]["a"]["type"] = "integer"
            again = (await rpc.send("tools/list")).json()["result"]["tools"]
            assert again[0]["inputSchema"]["properties"]["a"]["type"] == "string"

    anyio.run(main)


def test_handlers_must_be_async_functions(tmp_path):
    server = mk(tmp_path)
    with pytest.raises(TypeError):

        @server.tool("t", description="d", input_schema=schema())
        def h(call):
            return "x"


def test_annotations_are_validated_with_the_sdk_type(tmp_path):
    server = mk(tmp_path)
    with pytest.raises(ValueError):

        @server.tool("t", description="d", input_schema=schema(), annotations={"readOnlyHint": "maybe"})
        async def h(call):
            return "x"

    @server.tool("ok", description="d", input_schema=schema(), annotations={"readOnlyHint": True})
    async def h2(call):
        return "x"

    @server.tool("obj", description="d", input_schema=schema(),
                 annotations=mcp_types.ToolAnnotations(title="T"))  # fmt: skip
    async def h3(call):
        return "x"


def test_file_tool_schema_rules(tmp_path):
    server = mk(tmp_path)
    spec = FileSpec(accept=("text/plain",), max_size=100)

    def reg(name, sch, files, **kw):
        @server.tool(name, description="d", input_schema=sch, files=files, **kw)
        async def h(call):
            return "x"

    with pytest.raises(ValueError):  # a property of the same name
        reg("a", {"type": "object", "properties": {"doc": {"type": "string"}}}, {"doc": spec})
    for keyword in ("allOf", "anyOf", "oneOf"):
        with pytest.raises(ValueError):
            reg("b", {"type": "object", "properties": {}, keyword: [{}]}, {"doc": spec})
    with pytest.raises(ValueError):
        reg("c", {"type": "object", "properties": {}, "x-mcp-file": {}}, {"doc": spec})
    with pytest.raises(ValueError):
        reg("d", schema(), {f"f{i}": spec for i in range(9)})
    with pytest.raises(ValueError):
        reg("e", schema(), {"doc": "not a spec"})
    reg("many", schema(), {f"f{i}": spec for i in range(8)})


def test_file_tool_listing_and_default_annotations(tmp_path):
    server = mk(tmp_path)
    spec = FileSpec(accept=("text/plain",), max_size=100)

    @server.tool(
        "opt",
        description="d",
        input_schema={"type": "object", "properties": {"n": {"type": "string"}}},
        files={"doc": spec, "other": spec},
    )
    async def h(call):
        return "x"

    @server.tool("req", description="d", input_schema={"type": "object", "required": ["doc"]},
                 files={"doc": spec})  # fmt: skip
    async def h2(call):
        return "x"

    @server.tool("annotated", description="d", input_schema=schema(), files={"doc": spec},
                 annotations={"readOnlyHint": True})  # fmt: skip
    async def h3(call):
        return "x"

    async def main():
        async with serving(server) as rpc:
            tools = {t["name"]: t for t in (await rpc.send("tools/list")).json()["result"]["tools"]}
            opt = tools["opt"]["inputSchema"]
            assert opt["properties"]["doc"] == spec.input_schema()
            assert opt["properties"]["n"] == {"type": "string"}
            assert "required" not in opt  # the author chooses what is required
            assert tools["req"]["inputSchema"]["required"] == ["doc"]
            assert tools["opt"]["annotations"] == {"readOnlyHint": False, "destructiveHint": True}
            assert tools["annotated"]["annotations"] == {"readOnlyHint": True}

    anyio.run(main)


def test_graph_tools_are_validated_at_registration(tmp_path):
    server = mk(tmp_path)
    with pytest.raises(TypeError):
        server.graph_tool("g", object(), description="d", input_schema=schema())
    bad = StateGraph(GState)
    bad.add_node("a", lambda s: {})  # no edge from START: cannot compile
    with pytest.raises(ValueError):
        server.graph_tool("g", bad, description="d", input_schema=schema())
    with pytest.raises(ValueError):
        server.graph_tool("g", StateGraph(GState), description="d", input_schema={"type": "string"})
    with pytest.raises(TypeError):
        server.graph_tool("g", StateGraph(GState), description="d", input_schema=schema(), task="yes")


def test_nothing_can_be_registered_after_asgi_app_and_it_is_single_use(tmp_path):
    server, _ = build(tmp_path)
    server.asgi_app()
    with pytest.raises(RuntimeError):
        server.asgi_app()
    with pytest.raises(RuntimeError):

        @server.tool("late", description="d", input_schema=schema())
        async def h(call):
            return "x"

    with pytest.raises(RuntimeError):
        server.graph_tool("late_graph", StateGraph(GState), description="d", input_schema=schema())


def test_host_rules(tmp_path):
    for host in ("0.0.0.0", "example.com", "192.168.1.5", ""):
        server = mk(tmp_path)
        with pytest.raises(ValueError):
            server.asgi_app(host=host)
        server.asgi_app()  # a rejected call does not use up the single call
    for host in ("127.0.0.1", "localhost", "::1"):
        mk(tmp_path).asgi_app(host=host)


class Verifier:
    TOKENS = {"tok-alice": "alice", "tok-bob": "bob"}

    async def verify_token(self, token: str) -> AccessToken | None:
        subject = self.TOKENS.get(token)
        if subject is None:
            return None
        return AccessToken(token=token, client_id="client", scopes=[], subject=subject)


AUTH = AuthSettings(
    issuer_url="https://issuer.example.com", resource_server_url=None, validate_token_resource=False
)


@pytest.mark.parametrize("readme", ["README.md", "README.ko.md"])
@pytest.mark.parametrize("validate_resource", [True, False])
def test_readme_verifier_checks_the_resource(tmp_path, readme, validate_resource):
    resource = BASE + "/mcp"
    other = BASE + "/other"
    overrides = {
        "single": {}, "multiple": {"aud": [other, resource]}, "other": {"aud": other},
        "missing": {"aud": None}, "mixed": {"aud": [resource, 1]}, "scope": {"scope": ["read"]},
        "client": {"client_id": ["client"]}, "expiry": {"exp": "never"},
    }

    async def check_token(token):
        return {
            "aud": resource, "sub": "reader", "client_id": "client",
            "iss": BASE, "exp": int(time.time()) + 600, **overrides[token],
        }

    doc = (Path(__file__).resolve().parents[1] / readme).read_text(encoding="utf-8")
    blocks = (part.split("\n```", 1)[0] for part in doc.split("```python\n")[1:])
    [example] = [code for code in blocks if "class MyTokenVerifier:" in code]
    auth = AuthSettings(
        issuer_url=BASE, resource_server_url=resource, validate_token_resource=validate_resource
    )
    namespace = {"check_token": check_token, "settings": auth}
    exec(example, namespace)
    assert namespace["RESOURCE_URL"] == resource
    verifier = namespace["MyTokenVerifier"]()

    async def main():
        server, _ = build(tmp_path)
        async with serving(server, auth=auth, token_verifier=verifier) as rpc:
            for token in overrides:
                status = 200 if token in ("single", "multiple") else 401
                response = await rpc.as_(token=token).tool("plain_str", {})
                assert response.status_code == status
                if status == 200:
                    assert (await verifier.verify_token(token)).resource == resource

    anyio.run(main)


def test_auth_needs_both_halves_and_allows_any_host(tmp_path):
    with pytest.raises(ValueError):
        mk(tmp_path).asgi_app(auth=AUTH)
    with pytest.raises(ValueError):
        mk(tmp_path).asgi_app(token_verifier=Verifier())
    with pytest.raises(ValueError):
        mk(tmp_path).asgi_app(auth=AUTH, host="0.0.0.0")
    server = ExtensionServer("s", keys=KEYS, data_dir=tmp_path / "d2", public_url="https://mcp.example.com")
    server.asgi_app(auth=AUTH, token_verifier=Verifier(), host="0.0.0.0")


def test_a_public_url_that_is_not_local_needs_auth(tmp_path):
    server = ExtensionServer("s", keys=KEYS, data_dir=tmp_path / "d", public_url="https://mcp.example.com")
    with pytest.raises(ValueError):
        server.asgi_app()
    with pytest.raises(ValueError):
        server.asgi_app(host="localhost")
    server.asgi_app(auth=AUTH, token_verifier=Verifier())  # the failed calls did not use it up


def test_dns_rebinding_protection_stays_on_and_allows_the_public_host(tmp_path):
    async def main():
        server, _ = build(tmp_path)
        async with serving(server) as rpc:
            assert (await rpc.send("server/discover")).status_code == 200
            bad = await rpc.send("server/discover", headers={"Host": "evil.example.com"})
            assert bad.status_code == 421
            ok = await rpc.send("server/discover", headers={"Host": "localhost:9"})
            assert ok.status_code == 200

    anyio.run(main)
    with pytest.raises(ValueError):  # never turned off silently
        mk(tmp_path).asgi_app(
            transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False)
        )

    async def custom():
        server = ExtensionServer(
            "s", keys=KEYS, data_dir=tmp_path / "d3", public_url="https://mcp.example.com"
        )
        ts = TransportSecuritySettings(allowed_hosts=["other.example.com"])
        async with serving(server, base="https://mcp.example.com", token=None, auth=AUTH,
                           token_verifier=Verifier(), transport_security=ts) as rpc:  # fmt: skip
            r = await rpc.as_(token="tok-alice").send("server/discover")
            assert r.status_code == 200  # public_url's host was added
            r = await rpc.as_(token="tok-alice").send(
                "server/discover", headers={"Host": "other.example.com"}
            )
            assert r.status_code == 200
            r = await rpc.as_(token="tok-alice").send("server/discover", headers={"Host": "evil.example.com"})
            assert r.status_code == 421
        assert ts.allowed_hosts == ["other.example.com"]  # the caller's object is not modified

    anyio.run(custom)


# --- Capabilities and listing -----------------------------------------------------------------------


def make_skills(root: Path) -> dict[str, bytes]:
    """A skills directory, and the exact bytes of every file in it (by relative path)."""
    files = {
        "demo/SKILL.md": b"---\nname: demo\ndescription: A demo skill\n---\nUse me.\n",
        "demo/references/a b.md": "# Spaces and é\n".encode(),
        "demo/references/Guide%41.md": b"percent in the file name",
        "demo/scripts/tool.bin": bytes(range(256)),
        "other/SKILL.md": b"---\nname: other\ndescription: Another one\n---\nHello\n",
    }
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return files


def test_all_four_features_on_one_server(tmp_path):
    skills = tmp_path / "skills"
    make_skills(skills)

    async def main():
        server, _ = build(tmp_path, skills=skills)

        @server.tool("upload", description="d", input_schema=schema(),
                     files={"doc": FileSpec(accept=("text/plain",), max_size=100)})  # fmt: skip
        async def h(call):
            return "x"

        async with serving(server) as rpc:
            r = await rpc.send("server/discover")
            assert r.status_code == 200
            caps = r.json()["result"]["capabilities"]
            assert caps["extensions"] == {TASKS: {}, SKILLS: {}, FILES: {"upload": {}}}
            assert "maxInlineBytes" not in str(caps)
            assert "tools" in caps and "resources" in caps
            # The same for every client, every principal and every capability declaration.
            for other in (rpc.as_(caps={}), rpc.as_(caps={"extensions": {TASKS: {"revision": "9"}}})):
                assert (await other.send("server/discover")).json()["result"]["capabilities"] == caps

    anyio.run(main)


@pytest.mark.parametrize(
    ("graphs", "plain", "skills", "expected"),
    [
        (False, True, False, {FILES: {}}),  # plain tools may return files
        (True, False, False, {TASKS: {}}),
        (False, False, True, {SKILLS: {}}),
        (False, False, False, None),
    ],
)
def test_extensions_are_advertised_only_when_used(tmp_path, graphs, plain, skills, expected):
    async def main():
        skills_dir = None
        if skills:
            skills_dir = tmp_path / "sk"
            make_skills(skills_dir)
        server, _ = build(tmp_path, graphs=graphs, plain=plain, skills=skills_dir)
        async with serving(server) as rpc:
            caps = (await rpc.send("server/discover")).json()["result"]["capabilities"]
            assert caps.get("extensions") == expected

    anyio.run(main)


def test_inline_only_graphs_do_not_advertise_tasks(tmp_path):
    async def main():
        server, _ = build(tmp_path, plain=False)
        async with serving(server) as rpc:
            tools = {t["name"] for t in (await rpc.send("tools/list")).json()["result"]["tools"]}
            assert {"plan", "plan_inline"} <= tools

        only_inline = (
            mk(
                tmp_path,
            )
            if False
            else ExtensionServer("s", keys=KEYS, data_dir=tmp_path / "i", public_url=BASE)
        )
        builder = StateGraph(GState)
        builder.add_node("x", lambda s: {})
        builder.add_edge(START, "x")
        builder.add_edge("x", END)
        only_inline.graph_tool("g", builder, description="d", input_schema=schema(), task=False)
        async with serving(only_inline) as rpc:
            caps = (await rpc.send("server/discover")).json()["result"]["capabilities"]
            assert "extensions" not in caps or TASKS not in caps["extensions"]
            assert (await rpc.send("tasks/get", {"taskId": "x"}, name="x")).json()["error"]["code"] == -32601

    anyio.run(main)


def test_discover_is_fast_and_tools_list_is_the_same_for_every_client(tmp_path):
    async def main():
        server, _ = build(tmp_path)
        async with serving(server) as rpc:
            started = time.perf_counter()
            for _ in range(20):
                assert (await rpc.send("server/discover")).status_code == 200
            assert time.perf_counter() - started < 3
            full = (await rpc.send("tools/list")).json()["result"]
            none = (await rpc.as_(caps={}).send("tools/list")).json()["result"]
            assert full["tools"] == none["tools"]
            assert full["resultType"] == "complete"
            assert {t["name"] for t in full["tools"]} >= {"echo", "plan", "approve"}
            first = full["tools"][0]
            assert set(first) <= {"name", "description", "inputSchema", "annotations"}
            bad = await rpc.send("tools/list", {"cursor": "nope"})
            assert bad.status_code == 400 and error(bad)["code"] == -32602

    anyio.run(main)


# --- tools/call: order, errors, output -----------------------------------------------------------


def test_plain_tool_returns_a_valid_core_result(tmp_path):
    async def main():
        server, _ = build(tmp_path)
        async with serving(server) as rpc:
            result = await rpc.ok("echo", {"msg": "hi"})
            assert_core_result(result)
            assert text(result) == "echo:hi" and result["isError"] is False
            assert result["structuredContent"] == {"n": 1}
            assert text(await rpc.ok("plain_str")) == "just text"

    anyio.run(main)


def test_unknown_tool_and_bad_arguments(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            r = await rpc.tool("nope")
            assert r.status_code == 400 and error(r)["code"] == -32602
            for bad in ({"msg": 5}, {}, {"msg": "x" * 21}, {"msg": "ok", "extra": SECRET}):
                result = await rpc.ok("echo", bad)
                assert result["isError"] is True and result["resultType"] == "complete"
                assert SECRET not in text(result) and "x" * 21 not in text(result)
                assert_core_result(result)
            wrong = await rpc.ok("echo", {"msg": 5})
            assert "/msg" in text(wrong)
            assert "Invalid arguments" in text(wrong)
            # Bad arguments win over a requestState: nothing is opened, nothing runs.
            r = await rpc.ok("approve", {"item": 5}, state="garbage")
            assert r["isError"] is True and fx.started == []

    anyio.run(main)


def test_the_failing_location_is_limited_and_never_holds_a_value(tmp_path):
    server = mk(tmp_path)

    @server.tool("t", description="d", input_schema={
        "type": "object",
        "properties": {"m": {"type": "object", "additionalProperties": {"type": "integer"}}},
    })  # fmt: skip
    async def h(call):
        return "x"

    async def main():
        async with serving(server) as rpc:
            key = "k" * 5000
            result = await rpc.ok("t", {"m": {key: "value-" + SECRET}})
            assert result["isError"] is True
            assert SECRET not in text(result)
            assert len(text(result)) < 400

    anyio.run(main)


def test_unexpected_exceptions_become_one_fixed_error_and_log_only_the_type(tmp_path, caplog):
    watch_logs(caplog)

    async def main():
        server, _ = build(tmp_path)
        async with serving(server) as rpc:
            for name in (
                "boom",
                "mcp_error",
                "bad_return",
                "nan_out",
                "tuple_out",
                "bytes_text",
                "report_badfile",
            ):
                result = await rpc.ok(name)
                assert result["isError"] is True and GENERIC in text(result), name
                assert SECRET not in str(result)
                assert_core_result(result)
            fixed = {text(await rpc.ok(n)) for n in ("boom", "mcp_error", "nan_out")}
            assert len(fixed) == 1

    anyio.run(main)
    assert SECRET not in caplog.text
    assert "RuntimeError" in caplog.text and "MCPError" in caplog.text
    assert "boom" in caplog.text  # the tool name


def test_file_input_error_is_a_result_not_a_failure(tmp_path):
    async def main():
        server, _ = build(tmp_path)
        async with serving(server) as rpc:
            result = await rpc.ok("file_error")
            assert result["isError"] is True and "invalid size" in text(result)
            assert GENERIC not in text(result)

    anyio.run(main)


def test_structured_content_rules(tmp_path):
    async def main():
        server, _ = build(tmp_path)
        async with serving(server) as rpc:
            # 2026-07-28 allows any JSON value, so a list is fine.
            result = await rpc.ok("list_out")
            assert result["structuredContent"] == [1, 2, 3] and result["isError"] is False
            assert_core_result(result)

    anyio.run(main)


def test_downloads_are_real_and_only_with_the_declaration(tmp_path):
    async def main():
        server, _ = build(tmp_path)
        async with serving(server) as rpc:
            result = await rpc.ok("report")
            assert_core_result(result)
            [item] = result["_meta"][FILES]["downloads"]
            assert item["name"] == "r.txt" and item["size"] == len(b"hello report")
            assert item["digest"] == {"algorithm": "sha-256", "value": b64(b"hello report")}
            assert item["credentials"] == "omit"
            assert item["url"] not in text(result)
            got = await rpc.http.get(item["url"])
            assert got.status_code == 200 and got.content == b"hello report"
            assert hashlib.sha256(got.content).digest() == base64.urlsafe_b64decode(
                item["digest"]["value"] + "="
            )
            part = await rpc.http.get(item["url"], headers={"Range": "bytes=6-11"})
            assert part.status_code == 206 and part.content == b"report"

            for caps in (
                {},
                {"extensions": {FILES: {"upload": {}}}},
                {"extensions": {FILES: {"revision": "x", "download": {}}}},
            ):
                result = await rpc.as_(caps=caps).ok("report")
                assert_core_result(result)
                assert FILES not in result.get("_meta", {})
                assert "produced" in text(result) and "cannot receive" in text(result)
                assert "r.txt" not in text(result)

    anyio.run(main)


def test_undeclared_downloads_store_nothing(tmp_path):
    async def main():
        server, _ = build(tmp_path)
        async with serving(server) as rpc:
            await rpc.as_(caps={}).ok("report")
            assert list((tmp_path / "data" / "files" / "blobs").glob("*")) == []
            await rpc.ok("report")
            assert len(list((tmp_path / "data" / "files" / "blobs").glob("*"))) == 1

    anyio.run(main)


def test_no_downloads_with_is_error(tmp_path):
    async def main():
        server, _ = build(tmp_path)
        async with serving(server) as rpc:
            result = await rpc.ok("report_error")
            assert result["isError"] is True and FILES not in result.get("_meta", {})
            assert "produced" in text(result) and "r.txt" not in text(result)
            assert list((tmp_path / "data" / "files" / "blobs").glob("*")) == []

    anyio.run(main)


def test_a_failing_download_store_does_not_claim_the_tool_did_not_run(tmp_path, monkeypatch):
    async def main():
        server, _ = build(tmp_path)

        async def broken(self, key, data):
            raise OSError(SECRET)

        from mcp_extensions_kit.storage import LocalFileStorage

        monkeypatch.setattr(LocalFileStorage, "put", broken)
        async with serving(server) as rpc:
            result = await rpc.ok("report")
            assert result["isError"] is True and SECRET not in str(result)
            assert "did not run" not in text(result).lower() and "not run" not in text(result).lower()
            assert "ran" in text(result) or "part of its work" in text(result)

    anyio.run(main)


# --- Elicitation (plain tools) ---------------------------------------------------------------------


async def first_question(rpc: Rpc, name: str = "approve", args: dict[str, Any] | None = None):
    result = await rpc.ok(name, args if args is not None else {"item": "doc"})
    assert result["resultType"] == "input_required", result
    return result, result["requestState"], question_key(result)


def test_accept_flow_and_the_question_on_the_wire(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            result, state, key = await first_question(rpc)
            assert key == "confirm" and fx.effects == []
            request = result["inputRequests"]["confirm"]
            assert request["method"] == "elicitation/create"
            assert request["params"]["mode"] == "form" and request["params"]["message"] == "Delete doc?"
            assert len(state) < 32000
            final = await rpc.ok("approve", {"item": "doc"}, state=state, answers={"confirm": accept()})
            assert_core_result(final)
            assert text(final) == "deleted" and fx.effects == ["doc"]

    anyio.run(main)


def test_decline_and_cancel(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            for action, expected in (("decline", "declined"), ("cancel", "cancelled")):
                _, state, _ = await first_question(rpc)
                final = await rpc.ok(
                    "approve", {"item": "doc"}, state=state, answers={"confirm": {"action": action}}
                )
                assert text(final) == expected
            _, state, _ = await first_question(rpc)
            no = await rpc.ok("approve", {"item": "doc"}, state=state, answers={"confirm": accept(ok=False)})
            assert text(no) == "cancelled"
            assert fx.effects == []

    anyio.run(main)


def test_two_rounds_and_extra_answers_are_ignored(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            r1 = await rpc.ok("two_rounds")
            assert question_key(r1) == "first"
            r2 = await rpc.ok(
                "two_rounds", state=r1["requestState"],
                answers={
                    "first": accept(name="a"),
                    "second": accept(name="SNEAKY"),
                    "zzz": {"action": "accept"},
                },
            )  # fmt: skip
            assert question_key(r2) == "second", "only the pending key is taken"
            assert len(r2["inputRequests"]) == 1
            r3 = await rpc.ok("two_rounds", state=r2["requestState"], answers={"second": accept(name="b")})
            assert text(r3) == "both" and fx.effects == [("a", "b")]

    anyio.run(main)


def test_url_mode_needs_the_url_capability(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            result = await rpc.ok("url_ask")
            assert result["inputRequests"]["pay"]["params"]["mode"] == "url"
            final = await rpc.ok(
                "url_ask", state=result["requestState"], answers={"pay": {"action": "accept"}}
            )
            assert text(final) == "paid" and fx.effects == ["accept"]
            for caps in ({}, {"elicitation": {}}, {"elicitation": {"form": {}}}):
                r = await rpc.as_(caps=caps).tool("url_ask")
                assert r.status_code == 400 and error(r)["code"] == -32021
                assert error(r)["data"]["requiredCapabilities"] == {"elicitation": {"url": {}}}

    anyio.run(main)


def test_a_client_without_elicitation_gets_a_clean_error(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            r = await rpc.as_(caps={}).tool("approve", {"item": "x"})
            assert r.status_code == 400 and error(r)["code"] == -32021
            assert fx.effects == []

    anyio.run(main)


def test_a_changed_question_is_asked_again(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            r1 = await rpc.ok("drift")
            assert "number 0" in r1["inputRequests"]["confirm"]["params"]["message"]
            r2 = await rpc.ok("drift", state=r1["requestState"], answers={"confirm": accept()})
            assert r2["resultType"] == "input_required", "the old answer must not approve a new question"
            assert "number 1" in r2["inputRequests"]["confirm"]["params"]["message"]
            assert fx.effects == []

    anyio.run(main)


def test_premature_answers_are_ignored(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            r = await rpc.ok("approve", {"item": "x"}, answers={"confirm": accept()})
            assert r["resultType"] == "input_required" and fx.effects == []

    anyio.run(main)


def test_a_missing_or_bad_answer_does_not_run_the_tool(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            _, state, _ = await first_question(rpc)
            assert fx.started == ["doc"]
            again = await rpc.ok("approve", {"item": "doc"}, state=state, answers={"other": accept()})
            assert again["resultType"] == "input_required" and question_key(again) == "confirm"
            nothing = await rpc.ok("approve", {"item": "doc"}, state=state)
            assert nothing["resultType"] == "input_required"
            assert fx.started == ["doc"], "the handler did not run again"
            for bad in (
                {"action": "accept", "content": {"ok": "yes"}},
                {"action": "maybe"},
                {"action": "accept"},
                5,
            ):
                r = await rpc.tool("approve", {"item": "doc"}, state=state, answers={"confirm": bad})
                assert r.status_code == 400 and error(r)["code"] == -32602, bad
            assert fx.started == ["doc"]
            # The state is still good after all that.
            final = await rpc.ok("approve", {"item": "doc"}, state=state, answers={"confirm": accept()})
            assert text(final) == "deleted"

    anyio.run(main)


def test_the_missing_answer_path_checks_the_capability_again(tmp_path):
    async def main():
        server, _ = build(tmp_path)
        async with serving(server) as rpc:
            _, state, _ = await first_question(rpc)
            r = await rpc.as_(caps={}).tool("approve", {"item": "doc"}, state=state)
            assert r.status_code == 400 and error(r)["code"] == -32021

    anyio.run(main)


def test_bad_state_is_always_the_same_32602(tmp_path):
    async def main():
        clock = Clock()
        server, fx = build(tmp_path, clock=clock)
        async with serving(server) as rpc:
            _, state, _ = await first_question(rpc)
            _, other_state, _ = await first_question(rpc, "approve2", {"item": "doc"})
            cases = {
                "tampered": ("approve", {"item": "doc"}, tamper(state)),
                "garbage": ("approve", {"item": "doc"}, "not a token"),
                "empty": ("approve", {"item": "doc"}, ""),
                "huge": ("approve", {"item": "doc"}, "A" * 40000),
                "other arguments": ("approve", {"item": "other"}, state),
                "other tool": ("approve2", {"item": "doc"}, state),
                "state of another tool": ("approve", {"item": "doc"}, other_state),
                "plain tool with a state": ("echo", {"msg": "x"}, state),
                "file state": ("echo", {"msg": "x"}, "1.00.AAAA"),
            }
            bodies = set()
            for label, (name, args, tok) in cases.items():
                r = await rpc.tool(name, args, state=tok, answers={"confirm": accept()})
                assert r.status_code == 400 and error(r)["code"] == -32602, label
                bodies.add(error(r)["message"])
            assert len(bodies) == 1, bodies
            assert fx.effects == [] and fx.started == ["doc"]
            clock.now += 3601
            r = await rpc.tool("approve", {"item": "doc"}, state=state, answers={"confirm": accept()})
            assert r.status_code == 400 and error(r)["code"] == -32602
            assert fx.effects == []

    anyio.run(main)


def test_a_state_never_outlives_the_flow_even_across_rounds(tmp_path):
    async def main():
        clock = Clock()
        server, fx = build(tmp_path, clock=clock)
        async with serving(server) as rpc:
            r1 = await rpc.ok("two_rounds")
            clock.now += 3000  # round 2 comes late, but must not get a fresh hour
            r2 = await rpc.ok("two_rounds", state=r1["requestState"], answers={"first": accept(name="a")})
            clock.now += 700  # 3700 s after the flow started
            r = await rpc.tool("two_rounds", state=r2["requestState"], answers={"second": accept(name="b")})
            assert r.status_code == 400 and error(r)["code"] == -32602
            assert fx.effects == []

    anyio.run(main)


def test_a_replay_after_once_is_rejected_before_the_handler_runs(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            _, state, _ = await first_question(rpc)
            ok = await rpc.ok("approve", {"item": "doc"}, state=state, answers={"confirm": accept()})
            assert text(ok) == "deleted"
            before = (list(fx.started), list(fx.before_once))
            for _ in range(3):
                r = await rpc.tool("approve", {"item": "doc"}, state=state, answers={"confirm": accept()})
                assert r.status_code == 400 and error(r)["code"] == -32602
            assert (fx.started, fx.before_once) == before, "no code ran before once() on the replays"
            assert fx.effects == ["doc"]

    anyio.run(main)


def test_twenty_concurrent_retries_have_one_effect(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            _, state, _ = await first_question(rpc)
            replies = []

            async def one():
                replies.append(
                    await rpc.tool("approve", {"item": "doc"}, state=state, answers={"confirm": accept()})
                )

            async with anyio.create_task_group() as tg:
                for _ in range(20):
                    tg.start_soon(one)
            oks = [r for r in replies if r.status_code == 200 and text(r.json()["result"]) == "deleted"]
            rejected = [r for r in replies if r.status_code == 400 and error(r)["code"] == -32602]
            assert len(oks) == 1 and len(oks) + len(rejected) == 20
            assert fx.effects == ["doc"]

    anyio.run(main)


def test_an_author_cannot_swallow_the_pause_or_the_rejection(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            # except Exception does not catch the pause.
            r = await rpc.ok("swallow_exception")
            assert r["resultType"] == "input_required"
            ok = await rpc.ok("swallow_exception", state=r["requestState"], answers={"confirm": accept()})
            assert text(ok) == "ran" and fx.effects == ["accept"]
            r = await rpc.tool("swallow_exception", state=r["requestState"], answers={"confirm": accept()})
            assert error(r)["code"] == -32602  # the replay: caught before the handler runs
            # except BaseException swallows it, but the question is still asked.
            for name in ("swallow_base", "swallow_then_raise"):
                r = await rpc.ok(name)
                assert r["resultType"] == "input_required" and "confirm" in r["inputRequests"], name
                assert SECRET not in str(r)

    anyio.run(main)


def test_swallowing_a_failed_once_still_ends_in_32602(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            r = await rpc.ok("once_swallow", {"item": "x"})
            state = r["requestState"]
            first = await rpc.ok("once_swallow", {"item": "x"}, state=state, answers={"confirm": accept()})
            assert text(first) == "carried on" and fx.effects == ["once_swallow"]

            # Blind the pre-check, so that once() is the only gate left.
            async def not_yet(token):
                return False

            server._store.is_consumed = not_yet
            replay = await rpc.tool("once_swallow", {"item": "x"}, state=state, answers={"confirm": accept()})
            assert replay.status_code == 400 and error(replay)["code"] == -32602
            # The author swallowed the failure and went on: that part is theirs, the answer is still 32602.
            assert fx.effects == ["once_swallow", "once_swallow"]

    anyio.run(main)


def test_ask_inside_a_task_group_and_a_leaked_task(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            r = await rpc.ok("group_ask")
            assert r["resultType"] == "input_required" and "confirm" in r["inputRequests"]
            ok = await rpc.ok("leaky")
            assert text(ok) == "leaky done"
            await fx.leaked_task
            assert fx.leaked == ["RuntimeError", "RuntimeError"], "ask() and once() after the run ended"
            assert await rpc.ok("echo", {"msg": "still fine"})

    anyio.run(main)


@pytest.mark.parametrize("item", ["empty", "long", "number", "none"])
def test_ask_keys_are_validated(tmp_path, item):
    async def main():
        server, _ = build(tmp_path)
        async with serving(server) as rpc:
            result = await rpc.ok("bad_key", {"item": item})
            assert result["isError"] is True and GENERIC in text(result)

    anyio.run(main)


def test_same_key_rules_and_author_errors(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            r = await rpc.ok("same_key_twice")
            assert r["resultType"] == "input_required"
            r = await rpc.ok("same_key_twice", state=r["requestState"], answers={"k": accept()})
            assert r["isError"] is True and GENERIC in text(r), "same key, other request, same run"
            r = await rpc.ok("same_key_same")
            assert r["resultType"] == "input_required"
            ok = await rpc.ok("same_key_same", state=r["requestState"], answers={"k": accept()})
            assert text(ok) == "same" and fx.effects == [("accept", "accept")]
            r = await rpc.ok("ask_after_once")
            assert r["resultType"] == "input_required"
            bad = await rpc.ok("ask_after_once", state=r["requestState"], answers={"a": accept()})
            assert bad["isError"] is True and GENERIC in text(bad)
            r = await rpc.ok("once_then_ask_first")
            assert r["isError"] is True and GENERIC in text(r), "a question after once() is an author error"
            r = await rpc.ok("never_asks")
            assert text(r) == "ok"

    anyio.run(main)


def test_once_twice_is_a_no_op_and_the_first_call_without_a_question_is_not_protected(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            r = await rpc.ok("once_twice")
            state = r["requestState"]
            ok = await rpc.ok("once_twice", state=state, answers={"a": accept()})
            assert text(ok) == "ok" and fx.effects == ["twice"]
            # A call that never asks has no state to reuse: nothing stops a second, new call.
            await rpc.ok("never_asks")
            await rpc.ok("never_asks")
            assert fx.effects == ["twice", "never_asks", "never_asks"]

    anyio.run(main)


def test_ask_in_a_file_tool_is_an_author_error(tmp_path):
    server = mk(tmp_path)

    @server.tool("f", description="d", input_schema=schema(),
                 files={"doc": FileSpec(accept=("text/plain",), max_size=10)})  # fmt: skip
    async def h(call):
        call.ask("x", FormRequest("x", CONFIRM))
        return "x"

    async def main():
        async with serving(server) as rpc:
            result = await rpc.ok("f", {})
            assert result["isError"] is True and GENERIC in text(result)

    anyio.run(main)


def test_the_number_of_rounds_is_limited(tmp_path):
    async def main():
        server, _ = build(tmp_path)
        async with serving(server) as rpc:
            result = await rpc.ok("many_rounds")
            rounds = 0
            while result["resultType"] == "input_required":
                rounds += 1
                assert rounds < 100
                key = question_key(result)
                result = await rpc.ok("many_rounds", state=result["requestState"], answers={key: accept()})
            assert result["isError"] is True and rounds == server_module._MAX_ROUNDS
            assert GENERIC not in text(result) and "question" in text(result).lower()

    anyio.run(main)


def test_a_state_that_is_too_large_is_a_clean_error(tmp_path):
    async def main():
        server, _ = build(tmp_path)
        async with serving(server) as rpc:
            result = await rpc.ok("big_question")
            assert result["isError"] is True and "too large" in text(result)

    anyio.run(main)


# --- Graph tools: inline -------------------------------------------------------------------------------


def checkpoint_rows(tmp_path: Path, data: str = "data") -> int:
    db = tmp_path / data / "checkpoints.db"
    if not db.exists():
        return 0
    with contextlib.closing(sqlite3.connect(db)) as conn:
        tables = {r[0] for r in conn.execute("select name from sqlite_master where type='table'")}
        return sum(
            conn.execute(f"select count(*) from {t}").fetchone()[0]
            for t in tables & {"checkpoints", "writes"}
        )


def task_rows(tmp_path: Path, data: str = "data") -> int:
    db = tmp_path / data / "tasks.db"
    if not db.exists():
        return 0
    with contextlib.closing(sqlite3.connect(db)) as conn:
        return conn.execute("select count(*) from tasks").fetchone()[0]


def test_inline_graph_question_resumes_without_rerunning_finished_nodes(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            r1 = await rpc.ok("plan_inline", {"topic": "x"})
            assert r1["resultType"] == "input_required" and fx.runs == ["a", "b"]
            key = question_key(r1)
            assert "Name?" in r1["inputRequests"][key]["params"]["message"]
            final = await rpc.ok(
                "plan_inline", {"topic": "x"}, state=r1["requestState"], answers={key: accept(name="bob")}
            )
            assert_core_result(final)
            assert final["structuredContent"] == {"topic": "X", "name": "bob", "done": "X-bob"}
            assert fx.runs == ["a", "b", "b", "b-after", "c"], "node a is not run again"
            assert checkpoint_rows(tmp_path) == 0, "the finished run's checkpoints are deleted"
            # A replay is rejected and runs nothing.
            r = await rpc.tool(
                "plan_inline", {"topic": "x"}, state=r1["requestState"], answers={key: accept(name="bob")}
            )
            assert r.status_code == 400 and error(r)["code"] == -32602
            assert fx.runs == ["a", "b", "b", "b-after", "c"]

    anyio.run(main)


def test_a_graph_question_that_is_too_large_is_a_clean_error_and_leaves_no_run(tmp_path):
    """The inline graph refuses an oversized question like a plain tool does, and
    the run it started is deleted rather than kept for an answer it cannot show (#64)."""
    runs: list[str] = []

    def ask_big(state):
        runs.append("big")
        props = {f"p{i}": {"type": "string", "description": "d" * 300} for i in range(150)}
        ask_user(FormRequest("Big?", {"type": "object", "properties": props}))
        return {"done": "never reached"}

    builder = StateGraph(GState)
    builder.add_node("big", ask_big)
    builder.add_edge(START, "big")
    builder.add_edge("big", END)
    server, _ = build(tmp_path)
    server.graph_tool(
        "plan_big_question",
        builder,
        description="Asks a question too large to send",
        input_schema=schema(topic={"type": "string"}),
        task=False,
    )

    async def main():
        async with serving(server) as rpc:
            result = await rpc.ok("plan_big_question", {"topic": "x"})
            assert result["isError"] is True and "too large" in text(result)
            assert runs == ["big"], "the graph ran and asked"
            assert checkpoint_rows(tmp_path) == 0, "the run is deleted, not kept for a reply"

    anyio.run(main)


def build_pay(tmp_path: Path, amount: dict[str, int], paid: list[int], *, task: bool) -> ExtensionServer:
    def pay(state):
        now = amount["now"]
        if ask_user(FormRequest(f"Pay {now}?", CONFIRM)).accepted:
            paid.append(now)
        return {"done": str(now)}

    builder = StateGraph(GState)
    builder.add_node("pay", pay)
    builder.add_edge(START, "pay")
    builder.add_edge("pay", END)
    server, _ = build(tmp_path)
    server.graph_tool("pay", builder, description="Pays", input_schema=schema(), task=task)
    return server


def test_inline_graph_asks_again_when_the_question_changed(tmp_path):
    async def main():
        amount, paid = {"now": 10}, []
        async with serving(build_pay(tmp_path, amount, paid, task=False)) as rpc:
            r1 = await rpc.ok("pay")
            old = {question_key(r1): accept(ok=True)}
            amount["now"] = 500
            r2 = await rpc.ok("pay", state=r1["requestState"], answers=old)
            key = question_key(r2)
            assert r2["inputRequests"][key]["params"]["message"] == "Pay 500?"
            assert paid == []
            replay = await rpc.tool("pay", state=r1["requestState"], answers=old)
            assert replay.status_code == 400 and error(replay)["code"] == -32602 and paid == []
            done = await rpc.ok("pay", state=r2["requestState"], answers={key: accept(ok=True)})
            assert done["structuredContent"]["done"] == "500" and paid == [500]

    anyio.run(main)


def test_task_asks_again_when_the_question_changed_even_after_a_restart(tmp_path):
    async def main():
        amount, paid = {"now": 10}, []
        async with serving(build_pay(tmp_path, amount, paid, task=True)) as rpc:
            task_id = (await rpc.ok("pay"))["taskId"]
            first = question_key_of_task(await poll(rpc, task_id, "input_required"))
        amount["now"] = 500
        async with serving(build_pay(tmp_path, amount, paid, task=True)) as rpc:
            await rpc.task("tasks/update", task_id, inputResponses={first: accept(ok=True)})
            with anyio.fail_after(15):
                while True:
                    got = await poll(rpc, task_id, "input_required")
                    if first not in got["inputRequests"]:
                        break
                    await anyio.sleep(0.05)
            second = question_key_of_task(got)
            assert got["inputRequests"][second]["params"]["message"] == "Pay 500?" and paid == []
            await rpc.task("tasks/update", task_id, inputResponses={second: accept(ok=True)})
            done = await poll(rpc, task_id, "completed")
            assert done["result"]["structuredContent"]["done"] == "500" and paid == [500]

    anyio.run(main)


def question_key_of_task(result: dict[str, Any]) -> str:
    return next(iter(result["inputRequests"]))


def test_inline_graph_invalid_answer_can_be_corrected_and_missing_answers_ask_again(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            r1 = await rpc.ok("plan_inline", {"topic": "x"})
            key, state = question_key(r1), r1["requestState"]
            bad = await rpc.tool("plan_inline", {"topic": "x"}, state=state, answers={key: accept(name=5)})
            assert bad.status_code == 400 and error(bad)["code"] == -32602
            for answers in ({}, {"other": accept(name="a")}, None):
                again = await rpc.ok("plan_inline", {"topic": "x"}, state=state, answers=answers)
                assert again["resultType"] == "input_required" and again["requestState"] == state
                assert set(again["inputRequests"]) == {key}
            assert fx.runs == ["a", "b"], "nothing ran for the bad or missing answers"
            good = await rpc.ok("plan_inline", {"topic": "x"}, state=state, answers={key: accept(name="ok")})
            assert good["structuredContent"]["done"] == "X-ok"

    anyio.run(main)


def test_inline_graph_state_is_bound_and_cannot_be_tampered(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            r1 = await rpc.ok("plan_inline", {"topic": "x"})
            key, state = question_key(r1), r1["requestState"]
            answers = {key: accept(name="z")}
            for label, name, args, tok in (
                ("tampered", "plan_inline", {"topic": "x"}, tamper(state)),
                ("arguments", "plan_inline", {"topic": "y"}, state),
                ("tool", "plan_quick", {"topic": "x"}, state),
                ("ask state", "approve", {"item": "x"}, state),
            ):
                r = await rpc.tool(name, args, state=tok, answers=answers)
                assert r.status_code == 400 and error(r)["code"] == -32602, label
            assert fx.runs == ["a", "b"]
            ok = await rpc.ok("plan_inline", {"topic": "x"}, state=state, answers=answers)
            assert ok["structuredContent"]["done"] == "X-z"

    anyio.run(main)


def test_inline_graph_failures_are_generic_and_delete_the_thread(tmp_path, caplog):
    watch_logs(caplog)

    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            r = await rpc.ok("plan_boom", {"topic": "x"})
            assert r["isError"] is True and GENERIC in text(r) and SECRET not in str(r)
            assert checkpoint_rows(tmp_path) == 0
            # No question can be shown: -32021, and the thread is gone.
            r = await rpc.as_(caps={}).tool("plan_inline", {"topic": "x"})
            assert r.status_code == 400 and error(r)["code"] == -32021
            assert checkpoint_rows(tmp_path) == 0
            # A failure after the state was consumed.
            r1 = await rpc.ok("plan_late_fail", {"topic": "x"})
            key = question_key(r1)
            r2 = await rpc.ok(
                "plan_late_fail", {"topic": "x"}, state=r1["requestState"], answers={key: accept(name="n")}
            )
            assert r2["isError"] is True and GENERIC in text(r2) and SECRET not in str(r2)
            assert checkpoint_rows(tmp_path) == 0
            replay = await rpc.tool(
                "plan_late_fail", {"topic": "x"}, state=r1["requestState"], answers={key: accept(name="n")}
            )
            assert error(replay)["code"] == -32602
            assert fx.runs.count("late-fail") == 1
            quick = await rpc.ok("plan_quick", {"topic": "x"})
            assert quick["structuredContent"]["done"] == "quick" and checkpoint_rows(tmp_path) == 0

    anyio.run(main)
    assert SECRET not in caplog.text


def test_abandoned_inline_runs_are_cleaned_up_after_a_restart(tmp_path):
    async def main():
        clock = Clock()
        server, fx = build(tmp_path, clock=clock)
        async with serving(server) as rpc:
            await rpc.ok("plan_inline", {"topic": "x"})  # asks, and nobody ever answers
            assert checkpoint_rows(tmp_path) > 0
        clock.now += server_module._INLINE_RUN_TTL / 2
        server2, _ = build(tmp_path, clock=clock, fx=fx)
        async with serving(server2):
            assert checkpoint_rows(tmp_path) > 0, "a run that may still be answered is kept"
        clock.now += server_module._INLINE_RUN_TTL + server_module._TOKEN_GRACE + 10
        server3, _ = build(tmp_path, clock=clock, fx=fx)
        async with serving(server3):
            assert checkpoint_rows(tmp_path) == 0, "abandoned for good: deleted at startup"

    anyio.run(main)


def test_abandoned_inline_runs_are_cleaned_up_after_the_tool_is_renamed(tmp_path):
    def ask_node(state):
        answer = ask_user(FormRequest("Name?", NAME_FORM))
        return {"name": str(answer.accepted)}

    def deploy(clock: Clock, name: str) -> ExtensionServer:
        server = ExtensionServer("s", keys=KEYS, data_dir=tmp_path / "d", public_url=BASE, clock=clock)
        builder = StateGraph(GState)
        builder.add_node("n", ask_node)
        builder.add_edge(START, "n")
        builder.add_edge("n", END)
        server.graph_tool(name, builder, description="d", input_schema={"type": "object"}, task=False)
        return server

    async def main():
        clock = Clock()
        async with serving(deploy(clock, "ask")) as rpc:
            assert (await rpc.ok("ask"))["resultType"] == "input_required"  # nobody answers
        assert checkpoint_rows(tmp_path, "d") > 0
        clock.now += server_module._INLINE_RUN_TTL + server_module._TOKEN_GRACE + 10
        async with serving(deploy(clock, "ask_v2")):
            assert checkpoint_rows(tmp_path, "d") == 0, "deleted although no tool has the old name"

    anyio.run(main)


def test_inline_graph_answer_is_gone_after_the_run_expires(tmp_path):
    async def main():
        clock = Clock()
        server, fx = build(tmp_path, clock=clock)
        async with serving(server) as rpc:
            r1 = await rpc.ok("plan_inline", {"topic": "x"})
            clock.now += server_module._FLOW_TTL + 1
            r = await rpc.tool(
                "plan_inline",
                {"topic": "x"},
                state=r1["requestState"],
                answers={question_key(r1): accept(name="n")},
            )
            assert r.status_code == 400 and error(r)["code"] == -32602

    anyio.run(main)


# --- Graph tools: tasks ----------------------------------------------------------------------------------


def test_task_runs_through_working_input_required_completed(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            created = await rpc.ok("plan", {"topic": "t"})
            assert created["resultType"] == "task" and created["status"] == "working"
            tid = created["taskId"]
            got = await poll(rpc, tid, "input_required")
            assert got["resultType"] == "complete"
            key = next(iter(got["inputRequests"]))
            upd = await rpc.task("tasks/update", tid, inputResponses={key: accept(name="zed")})
            assert upd.status_code == 200 and upd.json()["result"]["resultType"] == "complete"
            done = await poll(rpc, tid, "completed")
            assert done["result"]["structuredContent"]["done"] == "T-zed"
            assert fx.runs.count("a") == 1 and fx.runs.count("c") == 1

    anyio.run(main)


def test_task_survives_a_restart_while_waiting_for_the_answer(tmp_path):
    async def main():
        fx = new_fx()
        server, _ = build(tmp_path, fx=fx)
        async with serving(server) as rpc:
            tid = (await rpc.ok("plan", {"topic": "r"}))["taskId"]
            got = await poll(rpc, tid, "input_required")
            key = next(iter(got["inputRequests"]))
        server2, _ = build(tmp_path, fx=fx)  # a brand-new server on the same data_dir and keys
        async with serving(server2) as rpc:
            again = await poll(rpc, tid, "input_required")
            assert set(again["inputRequests"]) == {key}
            await rpc.task("tasks/update", tid, inputResponses={key: accept(name="back")})
            done = await poll(rpc, tid, "completed")
            assert done["result"]["structuredContent"]["done"] == "R-back"
            assert fx.runs.count("a") == 1, "the finished node did not run again"

    anyio.run(main)


def test_tasks_are_used_only_when_declared_on_this_request(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            assert (await rpc.ok("plan", {"topic": "t"}))["resultType"] == "task"
            for caps in ({}, {"elicitation": {"form": {}}}, {"extensions": {TASKS: {"revision": "2"}}},
                         {"extensions": {FILES: {}}}):  # fmt: skip
                r = await rpc.as_(caps=caps | {"elicitation": {"form": {}}}).ok("plan", {"topic": "t"})
                assert r["resultType"] == "input_required", caps
            only = {"extensions": {TASKS: {}}}  # {} counts as declared
            assert (await rpc.as_(caps=only).ok("plan", {"topic": "t"}))["resultType"] == "task"
            assert (
                await rpc.as_(caps={}).tool("plan", {"topic": "t"})
            ).status_code == 400  # inline, no elicitation

    anyio.run(main)


def test_a_request_state_for_a_call_that_would_create_a_task_is_rejected(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            inline = await rpc.as_(caps={"elicitation": {"form": {}}}).ok("plan", {"topic": "t"})
            state, key = inline["requestState"], question_key(inline)
            before = task_rows(tmp_path)
            runs = list(fx.runs)
            r = await rpc.tool("plan", {"topic": "t"}, state=state, answers={key: accept(name="n")})
            assert r.status_code == 400 and error(r)["code"] == -32602
            r = await rpc.tool("plan", {"topic": "t"}, state="garbage")
            assert r.status_code == 400 and error(r)["code"] == -32602
            assert task_rows(tmp_path) == before and fx.runs == runs

    anyio.run(main)


def test_tasks_methods_check_version_then_capability_then_header(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            tid = (await rpc.ok("plan", {"topic": "t"}))["taskId"]
            enc = encode_header_value(tid)
            sentinel = "=?base64?" + base64.b64encode(tid.encode()).decode() + "?="
            for method in ("tasks/get", "tasks/cancel"):
                assert (await rpc.send(method, {"taskId": tid}, name=tid)).status_code == 200
                # The capability, with the data that tells the client what is needed.
                for caps in ({}, {"extensions": {TASKS: {"revision": "9"}}}, {"extensions": {FILES: {}}}):
                    r = await rpc.send(method, {"taskId": tid}, name=tid, caps=caps)
                    assert r.status_code == 400 and error(r)["code"] == -32021
                    assert error(r)["data"] == {"requiredCapabilities": {"extensions": {TASKS: {}}}}
                    assert tid not in r.text
                # The header: missing, wrong, duplicated, invalid base64, another task's id.
                bad = {
                    "missing": dict(headers={"Mcp-Name": None}),
                    "wrong": dict(name="other"),
                    "empty": dict(headers={"Mcp-Name": ""}),
                    "bad base64": dict(headers={"Mcp-Name": "=?base64?!!!!?="}),
                    "noncanonical": dict(
                        headers={
                            "Mcp-Name": "=?base64?"
                            + base64.b64encode(tid.encode()).decode().rstrip("=")
                            + "x?="
                        }
                    ),
                    "duplicated": dict(
                        headers={"Mcp-Name": None}, extra=[("Mcp-Name", enc), ("Mcp-Name", enc)]
                    ),
                    "upper": dict(name=tid.swapcase()),
                }
                for label, kw in bad.items():
                    r = await rpc.send(method, {"taskId": tid}, **kw)
                    assert r.status_code == 400 and error(r)["code"] == -32020, label
                    assert tid not in r.text and tid.swapcase() not in r.text
                ok = await rpc.send(method, {"taskId": tid}, headers={"Mcp-Name": sentinel})
                assert ok.status_code == 200, "a correct base64 sentinel is accepted"
            upd = await rpc.send("tasks/update", {"taskId": tid, "inputResponses": {}}, name="wrong")
            assert error(upd)["code"] == -32020 and upd.status_code == 400

    anyio.run(main)


def test_tasks_params_are_strict_and_unknown_ids_never_appear_in_errors(tmp_path):
    async def main():
        server, _ = build(tmp_path)
        async with serving(server) as rpc:
            tid = (await rpc.ok("plan", {"topic": "t"}))["taskId"]
            for params in ({}, {"taskId": 5}, {"taskId": tid, "extra": 1}, {"taskid": tid}):
                r = await rpc.send("tasks/get", params, name=tid)
                assert r.status_code == 400 and error(r)["code"] == -32602, params
            r = await rpc.send("tasks/update", {"taskId": tid}, name=tid)
            assert error(r)["code"] == -32602
            r = await rpc.send("tasks/update", {"taskId": tid, "inputResponses": []}, name=tid)
            assert error(r)["code"] == -32602
            unknown = "x" * 40
            for method, extra in (
                ("tasks/get", {}),
                ("tasks/cancel", {}),
                ("tasks/update", {"inputResponses": {}}),
            ):
                r = await rpc.send(method, {"taskId": unknown, **extra}, name=unknown)
                assert r.status_code == 400 and error(r)["code"] == -32602
                assert unknown not in r.text

    anyio.run(main)


def test_task_cancel(tmp_path):
    async def main():
        server, _ = build(tmp_path)
        async with serving(server) as rpc:
            tid = (await rpc.ok("plan", {"topic": "t"}))["taskId"]
            await poll(rpc, tid, "input_required")
            assert (await rpc.task("tasks/cancel", tid)).json()["result"]["resultType"] == "complete"
            assert (await poll(rpc, tid, "cancelled"))["status"] == "cancelled"

    anyio.run(main)


def test_an_older_client_gets_method_not_found_for_tasks_and_skills(tmp_path):
    async def main():
        skills = tmp_path / "sk"
        make_skills(skills)
        server, _ = build(tmp_path, skills=skills)
        async with serving(server) as rpc:
            legacy = Legacy(rpc.http)
            await legacy.start()
            for method, params in (
                ("tasks/get", {"taskId": "x"}),
                ("skills/list", {}),
                ("skills/get", {"uri": "x"}),
            ):
                reply = await legacy.call(method, params)
                assert reply["error"]["code"] == -32601 and reply["error"]["data"] == method

    anyio.run(main)


# --- Files -------------------------------------------------------------------------------------------------


def add_file_tools(server: ExtensionServer, fx: Fx) -> None:
    spec = FileSpec(accept=("text/plain",), max_size=1000)

    @server.tool(
        "upload",
        description="Takes a file",
        input_schema={"type": "object", "required": ["doc"]},
        files={"doc": spec},
    )
    async def upload(call):
        data = call.files["doc"].data
        fx.effects.append(("upload", data))
        return ToolOutput(text=f"got {len(data)} bytes", structured={"sha": b64(data)})

    @server.tool(
        "convert",
        description="File in, file out",
        input_schema={"type": "object", "required": ["doc"]},
        files={"doc": spec},
    )
    async def convert(call):
        fx.effects.append("convert")
        return ToolOutput(
            text="converted", files=[OutputFile("up.txt", "text/plain", call.files["doc"].data.upper())]
        )


def doc_meta(data: bytes, file_id: str = "f1") -> dict[str, Any]:
    return {"id": file_id, "name": "a.txt", "mimeType": "text/plain", "size": len(data),
            "digest": {"algorithm": "sha-256", "value": b64(data)}}  # fmt: skip


def test_upload_then_second_call_runs_exactly_once(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        add_file_tools(server, fx)
        async with serving(server) as rpc:
            args = {"doc": doc_meta(b"hello")}
            first = await rpc.ok("upload", args)
            assert first["resultType"] == "upload_required" and fx.effects == []
            [target] = first["uploads"]
            assert target["fileId"] == "f1" and target["method"] == "PUT" and target["credentials"] == "omit"
            assert SECRET not in str(first)
            put = await rpc.http.put(target["url"], content=b"hello", headers=target["headers"])
            assert 200 <= put.status_code < 300
            second = await rpc.ok("upload", args, state=first["requestState"])
            assert_core_result(second)
            assert text(second) == "got 5 bytes" and second["structuredContent"] == {"sha": b64(b"hello")}
            assert fx.effects == [("upload", b"hello")]
            replay = await rpc.tool("upload", args, state=first["requestState"])
            assert replay.status_code == 400 and error(replay)["code"] == -32602
            assert fx.effects == [("upload", b"hello")]

    anyio.run(main)


def test_concurrent_second_calls_run_once(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        add_file_tools(server, fx)
        async with serving(server) as rpc:
            args = {"doc": doc_meta(b"hello")}
            first = await rpc.ok("upload", args)
            [target] = first["uploads"]
            await rpc.http.put(target["url"], content=b"hello", headers=target["headers"])
            replies = []

            async def one():
                replies.append(await rpc.tool("upload", args, state=first["requestState"]))

            async with anyio.create_task_group() as tg:
                for _ in range(20):
                    tg.start_soon(one)
            assert sum(r.status_code == 200 for r in replies) == 1
            assert all(error(r)["code"] == -32602 for r in replies if r.status_code != 200)
            assert fx.effects == [("upload", b"hello")]

    anyio.run(main)


def test_a_missing_or_wrong_upload_does_not_run_the_tool(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        add_file_tools(server, fx)
        async with serving(server) as rpc:
            args = {"doc": doc_meta(b"hello")}
            first = await rpc.ok("upload", args)
            state = first["requestState"]
            nothing = await rpc.ok("upload", args, state=state)
            assert nothing["isError"] is True and "not been uploaded" in text(nothing)
            [target] = first["uploads"]
            wrong = await rpc.http.put(target["url"], content=b"hello world", headers=target["headers"])
            assert wrong.status_code >= 400
            assert fx.effects == []
            await rpc.http.put(target["url"], content=b"hello", headers=target["headers"])
            assert text(await rpc.ok("upload", args, state=state)) == "got 5 bytes"
            # Invalid metadata and a bad mime type are results, not failures.
            bad = await rpc.ok("upload", {"doc": {**doc_meta(b"x"), "mimeType": "image/png"}})
            assert bad["isError"] is True and GENERIC not in text(bad)
            big = await rpc.ok("upload", {"doc": {**doc_meta(b"x"), "size": 5000}})
            assert big["isError"] is True

    anyio.run(main)


def test_upload_and_download_declarations_are_checked_on_every_request(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        add_file_tools(server, fx)
        async with serving(server) as rpc:
            args = {"doc": doc_meta(b"hello")}
            for caps in (
                {},
                {"extensions": {FILES: {"download": {}}}},
                {"extensions": {FILES: {"revision": "1", "upload": {}}}},
            ):
                r = await rpc.as_(caps=caps).tool("upload", args)
                assert r.status_code == 400 and error(r)["code"] == -32021
                assert error(r)["data"]["requiredCapabilities"] == {"extensions": {FILES: {"upload": {}}}}
            assert fx.effects == []
            # Upload declared, download not: the tool runs and the result says so.
            up_only = {"extensions": {FILES: {"upload": {}}}}
            first = await rpc.as_(caps=up_only).ok("convert", {"doc": doc_meta(b"abc")})
            [target] = first["uploads"]
            await rpc.http.put(target["url"], content=b"abc", headers=target["headers"])
            final = await rpc.as_(caps=up_only).ok(
                "convert", {"doc": doc_meta(b"abc")}, state=first["requestState"]
            )
            assert FILES not in final.get("_meta", {}) and "cannot receive" in text(final)
            # Both declared: the converted file can be fetched.
            first = await rpc.ok("convert", {"doc": doc_meta(b"abc", "f2")})
            [target] = first["uploads"]
            await rpc.http.put(target["url"], content=b"abc", headers=target["headers"])
            final = await rpc.ok("convert", {"doc": doc_meta(b"abc", "f2")}, state=first["requestState"])
            [item] = final["_meta"][FILES]["downloads"]
            got = await rpc.http.get(item["url"])
            assert got.content == b"ABC" and item["size"] == 3 and item["digest"]["value"] == b64(b"ABC")

    anyio.run(main)


# --- Authentication ----------------------------------------------------------------------------------------


def test_real_authentication_with_two_users(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        add_file_tools(server, fx)
        async with serving(server, auth=AUTH, token_verifier=Verifier()) as rpc:
            alice, bob = rpc.as_(token="tok-alice"), rpc.as_(token="tok-bob")
            for who in (rpc.as_(token=None), rpc.as_(token="tok-nobody")):
                r = await who.send("server/discover")
                assert r.status_code == 401 and "www-authenticate" in r.headers
                assert (await who.tool("echo", {"msg": "x"})).status_code == 401
            assert (await alice.send("server/discover")).status_code == 200

            # An elicitation state is the user's own.
            r1 = await alice.ok("approve", {"item": "doc"})
            state = r1["requestState"]
            r = await bob.tool("approve", {"item": "doc"}, state=state, answers={"confirm": accept()})
            assert r.status_code == 400 and error(r)["code"] == -32602 and fx.effects == []
            assert (
                text(await alice.ok("approve", {"item": "doc"}, state=state, answers={"confirm": accept()}))
                == "deleted"
            )

            # So is a graph state, a task and an upload.
            g = await alice.ok("plan_inline", {"topic": "x"})
            r = await bob.tool(
                "plan_inline",
                {"topic": "x"},
                state=g["requestState"],
                answers={question_key(g): accept(name="b")},
            )
            assert error(r)["code"] == -32602
            tid = (await alice.ok("plan", {"topic": "x"}))["taskId"]
            await poll(alice, tid, "input_required")
            unknown = "u" * 43
            seen = []
            for method, extra in (
                ("tasks/get", {}),
                ("tasks/cancel", {}),
                ("tasks/update", {"inputResponses": {}}),
            ):
                theirs = await bob.send(method, {"taskId": tid, **extra}, name=tid)
                nothing = await bob.send(method, {"taskId": unknown, **extra}, name=unknown)
                assert theirs.status_code == nothing.status_code == 400
                assert error(theirs) == error(nothing), "another user's task looks exactly like no task"
                seen.append(error(theirs))
            assert (await poll(alice, tid, "input_required"))["status"] == "input_required"

            args = {"doc": doc_meta(b"hello")}
            up = await alice.ok("upload", args)
            [target] = up["uploads"]
            put = await rpc.http.put(
                target["url"], content=b"hello", headers=target["headers"]
            )  # no bearer token
            assert 200 <= put.status_code < 300, "file routes work with their own token"
            denied = await bob.tool("upload", args, state=up["requestState"])
            assert error(denied)["code"] == -32602
            assert text(await alice.ok("upload", args, state=up["requestState"])) == "got 5 bytes"
            made = await alice.ok("report")
            [item] = made["_meta"][FILES]["downloads"]
            assert (await rpc.http.get(item["url"])).content == b"hello report"
            assert (await rpc.http.get(item["url"] + "x")).status_code == 404
            assert (await rpc.http.put(target["url"].replace("/u/", "/u/zz"), content=b"x")).status_code in (
                404,
                415,
            )
            assert (await rpc.as_(token=None).send("tools/list")).status_code == 401, (
                "/mcp still needs a bearer token"
            )

    anyio.run(main)


class SubjectVerifier:
    """Two people sign in through one OAuth client. Any other token has whatever subject is set."""

    def __init__(self, subject: Any) -> None:
        self.subject = subject

    async def verify_token(self, token: str) -> AccessToken | None:
        subject = "alice" if token == "tok-alice" else self.subject
        # model_construct skips validation, like a careless verifier could.
        return AccessToken.model_construct(
            token=token, client_id="shared-client", scopes=[], subject=subject
        )


@pytest.mark.parametrize(
    "subject",
    [None, "", "  ", 7, ["alice"], b"alice"],
    ids=["missing", "empty", "blank", "number", "list", "bytes"],
)
def test_a_token_without_a_subject_cannot_run_tools(tmp_path, caplog, subject):
    watch_logs(caplog)
    token = "tok-private-value"

    async def main():
        server, fx = build(tmp_path)
        add_file_tools(server, fx)
        async with serving(server, auth=AUTH, token_verifier=SubjectVerifier(subject)) as rpc:
            who = rpc.as_(token=token)
            calls = [
                ("plain_str", {}),
                ("approve", {"item": "x"}),
                ("upload", {"doc": doc_meta(b"hello")}),
                ("plan_inline", {"topic": "x"}),
                ("plan", {"topic": "x"}),
            ]
            for name, arguments in calls:
                r = await who.tool(name, arguments)
                assert r.status_code == 400, (name, r.text)
                assert error(r)["message"] == "Request not permitted" and token not in r.text
            assert fx.started == [] and fx.runs == []
            assert checkpoint_rows(tmp_path) == 0

    anyio.run(main)
    logs = [r.getMessage() for r in caplog.records if "subject" in r.getMessage()]
    assert len(logs) == 1 and "token_verifier" in logs[0], "the developer is told once how to fix it"
    assert token not in caplog.text and "shared-client" not in caplog.text


class ChangingText(str):
    def __str__(self):
        self.calls = getattr(self, "calls", 0) + 1
        return f"text-{self.calls}"


class CustomUrl(HttpUrl):
    pass


class CustomClaims(dict):
    pass


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("subject", "\ud800"), ("client_id", "\ud800"), ("iss", "\ud800"),
        ("iss", 7), ("iss", ChangingText("text-1")), ("iss", CustomUrl(BASE)),
        ("claims", CustomClaims(iss="issuer")), ("subject", ChangingText("reader")),
    ],
    ids=["subject", "client", "issuer", "issuer-type", "issuer-text", "issuer-url",
         "claims-subtype", "subject-subtype"],
)
def test_identity_fields_require_valid_text(tmp_path, monkeypatch, field, value):
    fields = {"subject": "reader", "client_id": "client", "claims": {"iss": "issuer"}}
    if field == "iss":
        fields["claims"] = {"iss": value}
    else:
        fields[field] = value
    token = AccessToken.model_construct(token="test", scopes=[], **fields)
    server = mk(tmp_path)
    server.asgi_app(auth=AUTH, token_verifier=Verifier())
    monkeypatch.setattr(server_module, "get_access_token", lambda: token)
    monkeypatch.setattr(
        server_module, "authenticated_principal", lambda ctx: pytest.fail("ID must be checked first")
    )
    with pytest.raises(MCPError, match="Request not permitted"):
        server._principal(None)


def test_refused_claims_log_once(tmp_path, monkeypatch, caplog):
    server = mk(tmp_path)
    server.asgi_app(auth=AUTH, token_verifier=Verifier())
    token = AccessToken.model_construct(token="test", client_id="client", subject="reader", claims=[])
    monkeypatch.setattr(server_module, "get_access_token", lambda: token)
    for _ in range(2):
        with pytest.raises(MCPError, match="Request not permitted"):
            server._principal(None)
    [record] = caplog.records
    assert "token_verifier" in record.getMessage() and not record.args


def test_identity_lookup_logs_only_exception_type_once(tmp_path, monkeypatch, caplog):
    server = mk(tmp_path)

    def fail(ctx):
        raise RuntimeError("private detail")

    monkeypatch.setattr(server_module, "authenticated_principal", fail)
    for _ in range(2):
        with pytest.raises(MCPError, match="Request not permitted"):
            server._principal(None)
    [record] = caplog.records
    assert "RuntimeError" in record.getMessage() and "private detail" not in record.getMessage()
    assert record.exc_info is None


@pytest.mark.parametrize(
    "issuer", [AnyUrl(BASE), AnyHttpUrl(BASE), HttpUrl(BASE), Url(BASE), MultiHostUrl(BASE), BASE, None],
    ids=["any-url", "any-http-url", "http-url", "url", "multi-host-url", "text", "none"],
)
def test_valid_issuer_keeps_task_identity(tmp_path, issuer):
    class IssuerVerifier(Verifier):
        async def verify_token(self, token):
            return AccessToken(
                token=token, scopes=[], client_id="client", subject="reader",
                claims={} if issuer is None else {"iss": issuer},
            )

    async def main():
        server, _ = build(tmp_path)
        async with serving(server, auth=AUTH, token_verifier=IssuerVerifier()) as rpc:
            who = rpc.as_(token="test")
            task_id = (await who.ok("plan", {"topic": "t"}))["taskId"]
            expected = json.dumps(["client", str(issuer) if issuer is not None else None, "reader"],
                                  separators=(",", ":"))
            assert await server._store.get_task(task_id, expected) is not None
            assert (await who.task("tasks/get", task_id)).status_code == 200

    anyio.run(main)


@pytest.mark.parametrize("subject", ["  reader  ", "\u200b", "사용자🙂", "e\u0301"])
def test_valid_subjects_keep_their_stored_identity(tmp_path, subject):
    async def main():
        server, _ = build(tmp_path)
        async with serving(server, auth=AUTH, token_verifier=SubjectVerifier(subject)) as rpc:
            who = rpc.as_(token="test")
            task_id = (await who.ok("plan", {"topic": "t"}))["taskId"]
            expected = json.dumps(["shared-client", None, subject], separators=(",", ":"))
            record = await server._store.get_task(task_id, expected)
            assert record is not None and record.principal == expected
            assert (await who.task("tasks/get", task_id)).status_code == 200

    anyio.run(main)


def test_an_older_protocol_version_does_not_skip_the_subject_check(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server, auth=AUTH, token_verifier=SubjectVerifier(None)) as rpc:
            r = await rpc.as_(token="t").tool("plan_inline", {"topic": "x"}, version="2025-11-25")
            assert "Request not permitted" in r.text and fx.runs == []

    anyio.run(main)


def test_the_tool_list_is_the_same_with_and_without_a_subject(tmp_path):
    """It holds nothing about the user, so it is not refused."""

    async def main():
        server, _ = build(tmp_path)
        async with serving(server, auth=AUTH, token_verifier=SubjectVerifier(None)) as rpc:
            lists = [await rpc.as_(token=t).send("tools/list") for t in ("tok-alice", "tok-other")]
            assert [r.status_code for r in lists] == [200, 200]
            assert lists[0].json()["result"]["tools"] == lists[1].json()["result"]["tools"]

    anyio.run(main)


def test_people_without_a_subject_cannot_share_a_task(tmp_path):
    """They would all look like one user, so the first of them may not even create a task."""

    async def main():
        server, fx = build(tmp_path)
        async with serving(server, auth=AUTH, token_verifier=SubjectVerifier(None)) as rpc:
            created = await rpc.as_(token="tok-person-1").tool("plan", {"topic": "private"})
            assert created.status_code == 400, created.text
            assert error(created)["message"] == "Request not permitted" and fx.runs == []

    anyio.run(main)


def test_task_methods_refuse_a_token_without_a_subject(tmp_path):
    async def main():
        server, _ = build(tmp_path)
        async with serving(server, auth=AUTH, token_verifier=SubjectVerifier(None)) as rpc:
            alice, nobody = rpc.as_(token="tok-alice"), rpc.as_(token="tok-other")
            task_id = (await alice.ok("plan", {"topic": "t"}))["taskId"]
            waiting = await poll(alice, task_id, "input_required")
            answers = {next(iter(waiting["inputRequests"])): accept(name="mallory")}
            for method, extra in (
                ("tasks/get", {}),
                ("tasks/update", {"inputResponses": answers}),
                ("tasks/cancel", {}),
            ):
                r = await nobody.task(method, task_id, **extra)
                assert r.status_code == 400 and error(r)["message"] == "Request not permitted", method
            assert (await poll(alice, task_id, "input_required"))["inputRequests"]

    anyio.run(main)


def test_a_service_can_use_a_fixed_id_as_its_subject(tmp_path):
    async def main():
        server, _ = build(tmp_path)
        async with serving(server, auth=AUTH, token_verifier=SubjectVerifier("service:billing")) as rpc:
            service = rpc.as_(token="tok-service")
            task_id = (await service.ok("plan", {"topic": "t"}))["taskId"]
            assert (await poll(service, task_id, "input_required"))["status"] == "input_required"
            other = await rpc.as_(token="tok-alice").task("tasks/get", task_id)
            assert other.status_code == 400

    anyio.run(main)


def test_anonymous_cannot_be_forged_and_a_failing_principal_denies(tmp_path, monkeypatch):
    class Anon(Verifier):
        async def verify_token(self, token):
            return AccessToken(token=token, client_id="anonymous", scopes=[], subject="anonymous")

    async def main():
        server, fx = build(tmp_path)
        async with serving(server, auth=AUTH, token_verifier=Anon()) as rpc:
            who = rpc.as_(token="whatever")
            r1 = await who.ok("approve", {"item": "d"})
            assert r1["resultType"] == "input_required"
            ok = await who.ok(
                "approve", {"item": "d"}, state=r1["requestState"], answers={"confirm": accept()}
            )
            assert text(ok) == "deleted"

            def raising(ctx):
                raise RuntimeError(SECRET)

            monkeypatch.setattr(server_module, "authenticated_principal", raising)
            before = list(fx.started)
            r = await who.tool("approve", {"item": "d"})
            assert r.status_code == 400 and SECRET not in r.text and fx.started == before
            monkeypatch.setattr(server_module, "authenticated_principal", lambda ctx: "anonymous")
            r = await who.tool("approve", {"item": "d"})
            assert r.status_code == 400 and fx.started == before, (
                "an authenticated principal can never be 'anonymous'"
            )
            monkeypatch.setattr(server_module, "authenticated_principal", lambda ctx: None)
            r = await who.tool("approve", {"item": "d"})
            assert r.status_code == 400 and fx.started == before, (
                "auth is on, so no principal means no access"
            )

    anyio.run(main)


# ---


def test_skills_bytes_round_trip_over_http(tmp_path):
    async def main():
        skills = tmp_path / "skills"
        files = make_skills(skills)
        server, _ = build(tmp_path, skills=skills)
        async with serving(server) as rpc:
            listing = (await rpc.send("skills/list")).json()["result"]
            assert (
                listing["resultType"] == "complete"
                and listing["ttlMs"] == 0
                and listing["cacheScope"] == "private"
            )
            uris: dict[str, dict[str, Any]] = {}
            for skill in listing["skills"]:
                for res in skill["resources"]:
                    uris[res["uri"]] = res
            assert len(uris) == len(files)
            assert any("%20" in u for u in uris) and any("%2541" in u for u in uris)
            rebuilt: dict[str, bytes] = {}
            for uri, res in uris.items():
                r = await rpc.send("resources/read", {"uri": uri}, name=uri)
                assert r.status_code == 200, uri
                [content] = r.json()["result"]["contents"]
                assert content["uri"] == uri
                data = content["text"].encode() if "text" in content else base64.b64decode(content["blob"])
                assert (
                    len(data) == res["size"] and "sha256:" + hashlib.sha256(data).hexdigest() == res["digest"]
                )
                rebuilt[uri] = data
            assert sorted(rebuilt.values()) == sorted(files.values())
            got = await rpc.send(
                "skills/get",
                {"uri": listing["skills"][0]["uri"]},
            )
            assert (
                got.status_code == 200 and got.json()["result"]["skill"]["uri"] == listing["skills"][0]["uri"]
            )

    anyio.run(main)


def test_resource_uris_are_looked_up_exactly(tmp_path):
    async def main():
        skills = tmp_path / "skills"
        make_skills(skills)
        server, _ = build(tmp_path, skills=skills)
        async with serving(server) as rpc:
            for uri in (
                "skill://demo/skill.md",
                "SKILL://demo/SKILL.md",
                "skill://demo/./SKILL.md",
                "skill://demo//SKILL.md",
                "skill://demo/references/a b.md",
                "skill://demo/references/GuideA.md",
                "skill://demo/references/Guide%41.md",
                "skill://demo/references/a%20B.md",
                "skill://demo/../demo/SKILL.md",
                "file:///etc/passwd",
                "",
                "x",
                "skill://demo/SKILL.md ",
                "skill://demo/references/a%2520b.md",
            ):
                r = await rpc.send("resources/read", {"uri": uri}, name=uri)
                assert r.status_code == 400 and error(r)["code"] == -32602, repr(uri)
            ok = await rpc.send(
                "resources/read",
                {"uri": "skill://demo/references/a%20b.md"},
                name="skill://demo/references/a%20b.md",
            )
            assert ok.status_code == 200
            listing = (await rpc.send("resources/list")).json()["result"]
            assert len(listing["resources"]) == 5
            templates = (await rpc.send("resources/templates/list")).json()["result"]
            assert templates["resourceTemplates"] == []
            r = await rpc.send("skills/get", {"uri": "skill://nope/SKILL.md"})
            assert r.status_code == 400 and error(r)["code"] == -32602
            r = await rpc.send("skills/list", {"cursor": "bad"})
            assert error(r)["code"] == -32602

    anyio.run(main)


def test_without_a_skills_dir_there_are_no_skill_methods(tmp_path):
    async def main():
        server, _ = build(tmp_path)
        async with serving(server) as rpc:
            for method, params in (("skills/list", {}), ("skills/get", {"uri": "x"})):
                assert error(await rpc.send(method, params))["code"] == -32601
            caps = (await rpc.send("server/discover")).json()["result"]["capabilities"]
            assert "resources" not in caps

    anyio.run(main)


def test_skill_errors_do_not_leak_exception_text(tmp_path, monkeypatch):
    async def main():
        skills = tmp_path / "skills"
        make_skills(skills)
        server, _ = build(tmp_path, skills=skills)
        async with serving(server) as rpc:

            def boom(self, *a, **k):
                raise RuntimeError(SECRET)

            from mcp_extensions_kit.skills import SkillCatalog

            for attr in ("list", "get", "list_resources", "read"):
                monkeypatch.setattr(SkillCatalog, attr, boom)
            for method, params in (
                ("skills/list", {}),
                ("skills/get", {"uri": "x"}),
                ("resources/list", {}),
                ("resources/read", {"uri": "x"}),
            ):
                r = await rpc.send(method, params, name="x" if method == "resources/read" else None)
                assert SECRET not in r.text and error(r)["code"] == -32603, method

    anyio.run(main)


# ---


class Legacy:
    """A 2025-11-25 client: the initialize handshake, no per-request envelope."""

    def __init__(self, http: httpx.AsyncClient, meta: dict[str, Any] | None = None) -> None:
        self.http, self.meta, self.ids = http, meta, itertools.count(1)

    async def start(self) -> dict[str, Any]:
        r = await self.http.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 0, "method": "initialize",
                  "params": {
                      "protocolVersion": LEGACY,
                      "capabilities": {},
                      "clientInfo": {"name": "old", "version": "1"},
                  }},
            headers={"Accept": "application/json, text/event-stream"},
        )  # fmt: skip
        assert r.status_code == 200, r.text
        await self.http.post(
            "/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"},
            headers={"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": LEGACY},
        )  # fmt: skip
        return r.json()["result"]

    async def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = dict(params or {})
        if self.meta is not None:
            params["_meta"] = self.meta
        r = await self.http.post(
            "/mcp", json={"jsonrpc": "2.0", "id": next(self.ids), "method": method, "params": params},
            headers={"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": LEGACY},
        )  # fmt: skip
        return r.json()


def test_an_older_client_can_list_call_plain_tools_and_read_resources(tmp_path):
    async def main():
        skills = tmp_path / "skills"
        make_skills(skills)
        server, fx = build(tmp_path, skills=skills)
        add_file_tools(server, fx)
        async with serving(server) as rpc:
            # Capability claims in _meta are ignored on an older connection.
            claims = {CALLS: FULL, "io.modelcontextprotocol/protocolVersion": LEGACY}
            old = Legacy(rpc.http, meta=None)
            init = await old.start()
            assert init["protocolVersion"] == LEGACY and "tools" in init["capabilities"]
            tools = (await old.call("tools/list"))["result"]["tools"]
            new_tools = (await rpc.send("tools/list")).json()["result"]["tools"]
            assert tools == [{k: v for k, v in t.items()} for t in new_tools] or {
                t["name"] for t in tools
            } == {t["name"] for t in new_tools}
            echo = (await old.call("tools/call", {"name": "echo", "arguments": {"msg": "hi"}}))["result"]
            assert text(echo) == "echo:hi" and echo["isError"] is False
            listed = (await old.call("resources/list"))["result"]
            assert len(listed["resources"]) == 5
            uri = "skill://demo/references/a%20b.md"
            read = (await old.call("resources/read", {"uri": uri}))["result"]
            assert read["contents"][0]["text"] == "# Spaces and é\n" and read["contents"][0]["uri"] == uri

            # Whatever the old client claims, it gets no task, no upload, no download and no question.
            claimed = Legacy(rpc.http, meta=claims)
            await claimed.start()
            reply = await claimed.call("tools/call", {"name": "plan", "arguments": {"topic": "t"}})
            assert reply["error"]["code"] == -32021 and "result" not in reply
            assert checkpoint_rows(tmp_path) == 0 and task_rows(tmp_path) == 0
            reply = await claimed.call("tools/call", {"name": "approve", "arguments": {"item": "x"}})
            assert reply["error"]["code"] == -32021 and fx.effects == []
            reply = await claimed.call(
                "tools/call", {"name": "upload", "arguments": {"doc": doc_meta(b"hello")}}
            )
            assert reply["error"]["code"] == -32021 and fx.effects == []
            made = (await claimed.call("tools/call", {"name": "report", "arguments": {}}))["result"]
            assert FILES not in made.get("_meta", {}) and "cannot receive" in text(made)
            tiny = (await claimed.call("tools/call", {"name": "list_out", "arguments": {}}))["result"]
            assert "structuredContent" not in tiny and text(tiny) == "x", (
                "a non-object structuredContent is not valid before 2026"
            )

    anyio.run(main)


def test_an_older_client_gets_a_graph_result_without_non_object_structured_content(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    marker = "LIST-VALUE-7731"

    def node(state):
        return {"name": "x"}

    def to_result(output):
        return {"content": [{"type": "text", "text": "ok"}], "structuredContent": [marker]}

    def to_object_result(output):
        return {"content": [{"type": "text", "text": "ok"}], "structuredContent": {"n": 1}}

    async def main():
        server = ExtensionServer("s", keys=KEYS, data_dir=tmp_path / "d", public_url=BASE)
        builder = StateGraph(GState)
        builder.add_node("n", node)
        builder.add_edge(START, "n")
        builder.add_edge("n", END)
        for name, make_result in (("g_list", to_result), ("g_obj", to_object_result)):
            server.graph_tool(
                name,
                builder,
                description="d",
                input_schema={"type": "object"},
                to_result=make_result,
                task=False,
            )
        async with serving(server) as rpc:
            old = Legacy(rpc.http)
            await old.start()
            reply = await old.call("tools/call", {"name": "g_list", "arguments": {}})
            assert "result" in reply, reply
            assert "structuredContent" not in reply["result"] and text(reply["result"]) == "ok"
            modern = await rpc.ok("g_list")
            assert modern["structuredContent"] == [marker] and text(modern) == "ok"
            # An object is valid on both versions, so both keep it.
            reply = await old.call("tools/call", {"name": "g_obj", "arguments": {}})
            assert reply["result"]["structuredContent"] == {"n": 1} and text(reply["result"]) == "ok"
            modern = await rpc.ok("g_obj")
            assert modern["structuredContent"] == {"n": 1} and text(modern) == "ok"

    anyio.run(main)
    for record in caplog.records:
        assert marker not in record.getMessage()
        assert record.exc_info is None or marker not in str(record.exc_info[1])


# ---


def record_lifespan(monkeypatch, events: list[str], *, sdk_fails: bool = False) -> None:
    """Wrap every part of the lifespan so that the order of entering and leaving shows."""
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

    from mcp_extensions_kit.tasks import TaskManager

    real_cp = server_module._open_checkpointer

    @asynccontextmanager
    async def checkpointer(path):
        async with real_cp(path) as saver:
            events.append("checkpointer up")
            try:
                yield saver
            finally:
                events.append("checkpointer down")

    monkeypatch.setattr(server_module, "_open_checkpointer", checkpointer)

    real_tasks = TaskManager.run

    def tasks_run(self):
        @asynccontextmanager
        async def wrapped():
            async with real_tasks(self):
                events.append("tasks up")
                try:
                    yield
                finally:
                    events.append("tasks down")

        return wrapped()

    monkeypatch.setattr(TaskManager, "run", tasks_run)

    real_sdk = StreamableHTTPSessionManager.run

    def sdk_run(self):
        @asynccontextmanager
        async def wrapped():
            if sdk_fails:
                raise RuntimeError(SECRET)
            async with real_sdk(self):
                events.append("sdk up")
                try:
                    yield
                finally:
                    events.append("sdk down")

        return wrapped()

    monkeypatch.setattr(StreamableHTTPSessionManager, "run", sdk_run)

    real_loop = ExtensionServer._cleanup_loop

    async def loop(self, *, task_status=anyio.TASK_STATUS_IGNORED):
        events.append("cleanup up")
        try:
            await real_loop(self, task_status=task_status)
        finally:
            events.append("cleanup down")

    monkeypatch.setattr(ExtensionServer, "_cleanup_loop", loop)


def test_lifespan_enters_and_leaves_in_order(tmp_path, monkeypatch):
    events: list[str] = []
    record_lifespan(monkeypatch, events)

    async def main():
        server, _ = build(tmp_path)
        async with serving(server) as rpc:
            assert (await rpc.send("server/discover")).status_code == 200
            assert events == ["checkpointer up", "tasks up", "cleanup up", "sdk up"]
        assert events[4:] == ["sdk down", "cleanup down", "tasks down", "checkpointer down"]
        assert server._store._closed is True

    anyio.run(main)


def test_nothing_is_opened_before_the_app_starts_and_a_plain_server_opens_no_checkpointer(tmp_path):
    async def main():
        server, _ = build(tmp_path, graphs=False)
        app = server.asgi_app()
        assert not (tmp_path / "data" / "tasks.db").exists()
        assert not (tmp_path / "data" / "checkpoints.db").exists()
        async with app.router.lifespan_context(app):
            pass
        assert not (tmp_path / "data" / "checkpoints.db").exists()

    anyio.run(main)


def test_startup_failure_unwinds_everything_that_was_opened(tmp_path, monkeypatch, caplog):
    watch_logs(caplog)
    events: list[str] = []
    record_lifespan(monkeypatch, events, sdk_fails=True)

    async def main():
        server, _ = build(tmp_path)
        app = server.asgi_app()
        with pytest.raises(RuntimeError):
            async with app.router.lifespan_context(app):
                raise AssertionError("must not start")
        assert events == [
            "checkpointer up",
            "tasks up",
            "cleanup up",
            "cleanup down",
            "tasks down",
            "checkpointer down",
        ]
        assert server._store._closed is True

    anyio.run(main)


def test_a_failing_checkpointer_leaves_nothing_open(tmp_path, monkeypatch):
    @asynccontextmanager
    async def broken(path):
        raise OSError(SECRET)
        yield  # pragma: no cover

    monkeypatch.setattr(server_module, "_open_checkpointer", broken)

    async def main():
        server, _ = build(tmp_path)
        app = server.asgi_app()
        with pytest.raises(OSError):
            async with app.router.lifespan_context(app):
                raise AssertionError("must not start")
        assert server._store._closed is True

    anyio.run(main)


@pytest.mark.skipif(os.name == "nt", reason="POSIX record locks")
def test_opening_the_checkpointer_keeps_other_connections_file_lock(tmp_path, lock_seen_from_another_process):
    # POSIX record locks belong to the process: closing any descriptor of the file drops them all.
    db = tmp_path / "checkpoints.db"

    async def main():
        async with server_module._open_checkpointer(db):
            pass  # creates the file and its tables
        with contextlib.closing(sqlite3.connect(db)) as first:
            first.execute("PRAGMA journal_mode=WAL")
            first.execute("SELECT count(*) FROM checkpoints").fetchone()
            assert lock_seen_from_another_process(db) == "locked"
            async with server_module._open_checkpointer(db):
                assert lock_seen_from_another_process(db) == "locked"

    anyio.run(main)


def test_cancelling_the_app_closes_everything_without_hanging(tmp_path, monkeypatch):
    events: list[str] = []
    record_lifespan(monkeypatch, events)

    async def main():
        server, _ = build(tmp_path)
        app = server.asgi_app()
        up = anyio.Event()
        savers = []
        real = server_module._open_checkpointer

        @asynccontextmanager
        async def spy(path):
            async with real(path) as saver:
                savers.append(saver)
                yield saver

        monkeypatch.setattr(server_module, "_open_checkpointer", spy)
        with anyio.fail_after(20):
            async with anyio.create_task_group() as tg:

                async def life():
                    async with app.router.lifespan_context(app):
                        up.set()
                        await anyio.sleep_forever()

                tg.start_soon(life)
                await up.wait()
                tg.cancel_scope.cancel()
        # The cleanup task is cancelled together with everything else, so only the order of the
        # context managers is fixed: the SDK, then the tasks, then the checkpointer.
        downs = [e for e in events if e.endswith("down")]
        assert {"sdk down", "cleanup down", "tasks down", "checkpointer down"} == set(downs)
        assert downs.index("sdk down") < downs.index("tasks down") < downs.index("checkpointer down")
        assert server._store._closed is True
        with pytest.raises((ValueError, ConnectionError, RuntimeError, AttributeError)):
            await savers[0].conn.execute("select 1")

    anyio.run(main)


def test_cancelling_in_the_middle_of_startup_closes_what_was_opened(tmp_path, monkeypatch):
    async def main():
        server, _ = build(tmp_path)
        app = server.asgi_app()
        savers = []
        real = server_module._open_checkpointer

        @asynccontextmanager
        async def slow(path):
            async with real(path) as saver:
                savers.append(saver)
                await anyio.sleep(30)  # still starting up when cancelled
                yield saver

        monkeypatch.setattr(server_module, "_open_checkpointer", slow)
        with anyio.fail_after(20):
            async with anyio.create_task_group() as tg:

                async def life():
                    async with app.router.lifespan_context(app):
                        raise AssertionError("must not start")

                tg.start_soon(life)
                while not savers:  # noqa: ASYNC110
                    await anyio.sleep(0.01)
                tg.cancel_scope.cancel()
        assert server._store._closed is True
        with pytest.raises((ValueError, ConnectionError, RuntimeError, AttributeError)):
            await savers[0].conn.execute("select 1")

    anyio.run(main)


def test_the_lifespan_runs_once(tmp_path, monkeypatch):
    events: list[str] = []

    async def main():
        server, _ = build(tmp_path)
        app = server.asgi_app()
        async with app.router.lifespan_context(app):
            with pytest.raises(RuntimeError):
                async with app.router.lifespan_context(app):
                    raise AssertionError("must not start")
        record_lifespan(monkeypatch, events)
        with pytest.raises(RuntimeError):
            async with app.router.lifespan_context(app):
                raise AssertionError("must not start")
        assert events == [], "a refused entry opens nothing"

    anyio.run(main)


def test_files_on_disk_are_private(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        add_file_tools(server, fx)
        async with serving(server) as rpc:
            tid = (await rpc.ok("plan", {"topic": "p"}))["taskId"]
            await poll(rpc, tid, "input_required")
            first = await rpc.ok("upload", {"doc": doc_meta(b"hello")})
            await rpc.http.put(
                first["uploads"][0]["url"], content=b"hello", headers=first["uploads"][0]["headers"]
            )
            data = tmp_path / "data"
            assert stat.S_IMODE(os.stat(data).st_mode) == 0o700
            assert stat.S_IMODE(os.stat(data / "files").st_mode) == 0o700
            seen = 0
            for base in ("tasks.db", "checkpoints.db"):
                for suffix in ("", "-wal", "-shm"):
                    path = data / (base + suffix)
                    if path.exists():
                        seen += 1
                        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600, path.name
            assert (data / "checkpoints.db-wal").exists() and (data / "checkpoints.db-shm").exists()
            assert seen >= 5
            for path in (data / "files").rglob("*"):
                if path.is_file():
                    assert stat.S_IMODE(os.stat(path).st_mode) & 0o077 == 0

    anyio.run(main)


def test_an_existing_loose_checkpoint_file_is_tightened(tmp_path):
    async def main():
        (tmp_path / "data").mkdir(mode=0o755)
        db = tmp_path / "data" / "checkpoints.db"
        db.write_bytes(b"")
        os.chmod(db, 0o644)
        server, _ = build(tmp_path)
        async with serving(server) as rpc:
            await rpc.ok("plan_quick", {"topic": "x"})
            assert stat.S_IMODE(os.stat(db).st_mode) == 0o600
            assert stat.S_IMODE(os.stat(tmp_path / "data").st_mode) == 0o700

    anyio.run(main)


def test_old_files_are_removed_at_startup_and_periodically(tmp_path, monkeypatch):
    async def main():
        clock = Clock()
        server, _ = build(tmp_path, clock=clock)
        await server._storage.put("old", b"x")
        clock.now += server_module._FILE_RETENTION + 10
        await server._storage.put("new", b"y")
        monkeypatch.setattr(server_module, "_CLEANUP_INTERVAL", 0.05)
        async with serving(server):
            assert await server._storage.stat("old") is None, "removed at startup"
            assert await server._storage.stat("new") is not None
            await server._storage.put("later", b"z")
            clock.now += server_module._FILE_RETENTION + 10
            with anyio.fail_after(10):
                while await server._storage.stat("later") is not None:  # noqa: ASYNC110
                    await anyio.sleep(0.05)

    anyio.run(main)
    assert server_module._FILE_RETENTION == 3 * 3600


def test_explicit_empty_storage_is_used_at_startup(tmp_path):
    from mcp_extensions_kit.state import StateCodec
    from mcp_extensions_kit.storage import LocalFileStorage

    cleanup_calls = []

    class EmptyStorage(LocalFileStorage):
        def __len__(self):
            return 0

        async def delete_older_than(self, cutoff):
            cleanup_calls.append(cutoff)
            return 0

    async def main():
        storage = EmptyStorage(tmp_path / "custom", public_url=BASE, codec=StateCodec(KEYS))
        custom_data = tmp_path / "explicit"
        server = ExtensionServer("custom", keys=KEYS, data_dir=custom_data, public_url=BASE, storage=storage)
        async with serving(server):
            assert len(cleanup_calls) == 1
            assert not (custom_data / "files").exists()

        default_data = tmp_path / "default"
        server = ExtensionServer("default", keys=KEYS, data_dir=default_data, public_url=BASE)
        async with serving(server):
            assert (default_data / "files").is_dir()

    anyio.run(main)


def test_a_failing_cleanup_logs_only_the_type_and_the_server_keeps_running(tmp_path, monkeypatch, caplog):
    watch_logs(caplog)
    from mcp_extensions_kit.storage import LocalFileStorage

    async def broken(self, cutoff):
        raise OSError(SECRET)

    monkeypatch.setattr(LocalFileStorage, "delete_older_than", broken)
    monkeypatch.setattr(server_module, "_CLEANUP_INTERVAL", 0.05)

    async def main():
        server, _ = build(tmp_path)
        async with serving(server) as rpc:
            await anyio.sleep(0.3)
            assert text(await rpc.ok("echo", {"msg": "up"})) == "echo:up"

    anyio.run(main)
    assert "OSError" in caplog.text and SECRET not in caplog.text


def test_expired_tasks_delete_their_runs_in_every_runner(tmp_path):
    async def main():
        clock = Clock()
        server, fx = build(tmp_path, clock=clock)
        async with serving(server) as rpc:
            tid = (await rpc.ok("plan", {"topic": "e"}))["taskId"]
            await poll(rpc, tid, "input_required")
            assert checkpoint_rows(tmp_path) > 0
        clock.now += 2 * 86_400
        server2, _ = build(tmp_path, clock=clock, fx=fx)
        async with serving(server2):
            assert checkpoint_rows(tmp_path) == 0

    anyio.run(main)


# ---


def test_no_secret_reaches_a_response_or_a_log(tmp_path, caplog):
    watch_logs(caplog)
    collected: list[str] = []

    async def main():
        server, fx = build(tmp_path)
        add_file_tools(server, fx)
        async with serving(server) as rpc:
            replies = []
            for r in (
                await rpc.tool("echo", {"msg": 5, SECRET: SECRET}),
                await rpc.tool("boom", {}),
                await rpc.tool("mcp_error", {}),
                await rpc.tool("nan_out", {}),
                await rpc.tool("no_such_tool_" + SECRET, {}),
            ):
                replies.append(r)
            first = await rpc.ok("two_rounds")
            collected.append(first["requestState"])
            second = await rpc.ok(
                "two_rounds", state=first["requestState"], answers={"first": accept(name=SECRET)}
            )
            collected.append(second["requestState"])
            replies.append(
                await rpc.tool(
                    "two_rounds",
                    state=second["requestState"],
                    answers={
                        "second": accept(name=SECRET),
                        "first": {"action": "accept", "content": {"name": 7}},
                    },
                )
            )
            replies.append(
                await rpc.tool("two_rounds", state=tamper(second["requestState"]) + SECRET, answers={})
            )
            graph = await rpc.ok("plan_inline", {"topic": "t"})
            collected.append(graph["requestState"])
            replies.append(
                await rpc.tool(
                    "plan_inline",
                    {"topic": "t"},
                    state=graph["requestState"],
                    answers={
                        question_key(graph): {"action": "accept", "content": {"name": SECRET, "zzz": 1}}
                    },
                )
            )
            tid = (await rpc.ok("plan", {"topic": "t"}))["taskId"]
            collected.append(tid)
            await poll(rpc, tid, "input_required")
            replies.append(await rpc.send("tasks/get", {"taskId": tid + SECRET}, name=tid + SECRET))
            up = await rpc.ok("upload", {"doc": doc_meta(b"hello")})
            collected.append(up["requestState"])
            collected.append(up["uploads"][0]["url"].rsplit("/", 1)[1])
            replies.append(await rpc.tool("upload", {"doc": doc_meta(b"hello")}, state=up["requestState"]))
            made = await rpc.ok("report")
            collected.append(made["_meta"][FILES]["downloads"][0]["url"].rsplit("/", 1)[1])
            for r in replies:
                assert SECRET not in r.text
            assert SECRET not in str(first) + str(second) + str(graph)

    anyio.run(main)
    assert SECRET not in caplog.text
    for secret in collected:
        assert secret not in caplog.text, "a token, state or id reached a log"


# ---


def envelope(method: str, params: dict[str, Any] | None = None, name: str | None = None):
    body = dict(params or {})
    body["_meta"] = {"io.modelcontextprotocol/protocolVersion": PV, CALLS: FULL}
    headers = {
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": PV,
        "Mcp-Method": method,
    }
    if name is not None:
        headers["Mcp-Name"] = encode_header_value(name)
    return {"jsonrpc": "2.0", "id": 1, "method": method, "params": body}, headers


def test_starlette_test_client_host(tmp_path):
    from starlette.testclient import TestClient

    server, fx = build(tmp_path)
    app = server.asgi_app()
    with TestClient(app, base_url=BASE) as client:
        body, headers = envelope("server/discover")
        assert (
            TASKS
            in client.post("/mcp", json=body, headers=headers).json()["result"]["capabilities"]["extensions"]
        )
        body, headers = envelope("tools/call", {"name": "plan", "arguments": {"topic": "tc"}}, "plan")
        created = client.post("/mcp", json=body, headers=headers).json()["result"]
        assert created["resultType"] == "task"
        deadline = time.time() + 15
        while time.time() < deadline:
            body, headers = envelope("tasks/get", {"taskId": created["taskId"]}, created["taskId"])
            got = client.post("/mcp", json=body, headers=headers).json()["result"]
            if got["status"] == "input_required":
                break
            time.sleep(0.05)
        assert got["status"] == "input_required"
    assert server._store._closed is True


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def uvicorn_running(app, port: int):
    import uvicorn

    config = uvicorn.Config(
        app, host="127.0.0.1", port=port, access_log=False, log_level="warning", lifespan="on"
    )
    uv = uvicorn.Server(config)
    thread = threading.Thread(target=uv.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while not uv.started:
        assert thread.is_alive() and time.time() < deadline, "uvicorn did not start"
        time.sleep(0.02)
    try:
        yield uv
    finally:
        uv.should_exit = True
        thread.join(20)
        assert not thread.is_alive(), "uvicorn did not shut down"


def test_real_uvicorn_end_to_end_and_a_disconnect_cancels_an_inline_call(tmp_path):
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    server, fx = build(tmp_path, public=base)
    add_file_tools(server, fx)
    app = server.asgi_app()

    async def client() -> None:
        async with httpx.AsyncClient(base_url=base) as http:
            rpc = Rpc(http)
            caps = (await rpc.send("server/discover")).json()["result"]["capabilities"]
            assert set(caps["extensions"]) == {TASKS, FILES}
            assert text(await rpc.ok("echo", {"msg": "real"})) == "echo:real"
            first = await rpc.ok("approve", {"item": "z"})
            done = await rpc.ok(
                "approve", {"item": "z"}, state=first["requestState"], answers={"confirm": accept()}
            )
            assert text(done) == "deleted"
            tid = (await rpc.ok("plan", {"topic": "u"}))["taskId"]
            got = await poll(rpc, tid, "input_required")
            await rpc.task(
                "tasks/update", tid, inputResponses={next(iter(got["inputRequests"])): accept(name="uv")}
            )
            assert (await poll(rpc, tid, "completed"))["result"]["structuredContent"]["done"] == "U-uv"
            up = await rpc.ok("upload", {"doc": doc_meta(b"hello")})
            put = await http.put(
                up["uploads"][0]["url"], content=b"hello", headers=up["uploads"][0]["headers"]
            )
            assert put.status_code < 300
            assert (
                text(await rpc.ok("upload", {"doc": doc_meta(b"hello")}, state=up["requestState"]))
                == "got 5 bytes"
            )
            made = await rpc.ok("report")
            item = made["_meta"][FILES]["downloads"][0]
            got_file = await http.get(item["url"])
            assert got_file.content == b"hello report" and item["size"] == len(got_file.content)
            assert hashlib.sha256(got_file.content).digest() == base64.urlsafe_b64decode(
                item["digest"]["value"] + "="
            )

    with uvicorn_running(app, port):
        anyio.run(client)
        # Hang up in the middle of a call: the handler must be cancelled.
        body, headers = envelope("tools/call", {"name": "slow", "arguments": {}}, "slow")
        raw = httpx.Request("POST", base + "/mcp", json=body, headers=headers)
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            head = f"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {len(raw.content)}\r\n"
            head += "".join(
                f"{k}: {v}\r\n"
                for k, v in raw.headers.items()
                if k.lower() != "content-length" and k.lower() != "host"
            )
            sock.sendall(head.encode() + b"\r\n" + raw.content)
            assert fx.slow_started.wait(10)
        assert fx.slow_cancelled.wait(10), "a disconnect cancels the running call"
    assert server._store._closed is True


def test_a_used_graph_state_is_rejected_even_without_answers_and_concurrent_retries_run_once(tmp_path):
    async def main():
        server, fx = build(tmp_path)
        async with serving(server) as rpc:
            first = await rpc.ok("plan_inline", {"topic": "x"})
            key, state = question_key(first), first["requestState"]
            replies = []

            async def one():
                replies.append(
                    await rpc.tool(
                        "plan_inline", {"topic": "x"}, state=state, answers={key: accept(name="c")}
                    )
                )

            async with anyio.create_task_group() as tg:
                for _ in range(10):
                    tg.start_soon(one)
            assert sum(r.status_code == 200 for r in replies) == 1
            assert all(error(r)["code"] == -32602 for r in replies if r.status_code != 200)
            assert fx.runs.count("c") == 1 and fx.runs.count("b-after") == 1
            # Used: asking again with no answer must not turn into a new question.
            again = await rpc.tool("plan_inline", {"topic": "x"}, state=state)
            assert again.status_code == 400 and error(again)["code"] == -32602

    anyio.run(main)


# --- Review fixes ---


def token_rows(tmp_path: Path) -> int:
    db = tmp_path / "data" / "tasks.db"
    with contextlib.closing(sqlite3.connect(db)) as conn:
        return conn.execute("select count(*) from tokens").fetchone()[0]


def test_expired_single_use_tokens_are_deleted_without_any_task_graph(tmp_path):
    async def main():
        clock = Clock()
        server, fx = build(tmp_path, clock=clock, graphs=False)
        async with serving(server) as rpc:
            for i in range(5):
                _, state, _ = await first_question(rpc, "approve", {"item": f"d{i}"})
                done = await rpc.ok("approve", {"item": f"d{i}"}, state=state, answers={"confirm": accept()})
                assert text(done) == "deleted"
            assert token_rows(tmp_path) == 5
            await server._cleanup_pass()
            assert token_rows(tmp_path) == 5, "not expired yet"
            clock.now += 3 * 86_400
            await server._cleanup_pass()
            assert token_rows(tmp_path) == 0

    anyio.run(main)


def test_a_failing_token_cleanup_logs_only_the_type(tmp_path, caplog):
    watch_logs(caplog)

    async def main():
        server, _ = build(tmp_path, graphs=False)
        async with serving(server) as rpc:

            async def broken():
                raise OSError(SECRET)

            server._store.delete_expired = broken
            await server._cleanup_pass()
            assert text(await rpc.ok("echo", {"msg": "up"})) == "echo:up"

    anyio.run(main)
    assert "OSError" in caplog.text and SECRET not in caplog.text


async def raw_call(rpc: Rpc, name: str, arguments_json: str, state: str | None = None) -> httpx.Response:
    """A tools/call whose arguments are written as raw JSON text, so 1e999 and NaN can be sent."""
    method = "tools/call"
    meta = {
        "io.modelcontextprotocol/protocolVersion": PV,
        CALLS: rpc.caps,
    }
    extra = f', "requestState": {json.dumps(state)}' if state else ""
    body = (
        f'{{"jsonrpc":"2.0","id":1,"method":"{method}","params":{{"name":"{name}",'
        f'"arguments":{arguments_json},"_meta":{json.dumps(meta)}{extra}}}}}'
    )
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "MCP-Protocol-Version": PV,
        "Mcp-Method": method,
        "Mcp-Name": name,
    }
    return await rpc.http.post("/mcp", content=body.encode(), headers=headers)


@pytest.mark.parametrize("number", ["1e999", "-1e999", "NaN", "Infinity"])
def test_non_finite_numbers_are_rejected_before_anything_runs(tmp_path, number):
    async def main():
        server, fx = build(tmp_path)
        add_file_tools(server, fx)

        @server.tool("numbers", description="d", input_schema=schema(n={"type": "number"}))
        async def numbers(call):
            fx.started.append("numbers")
            call.ask("q", FormRequest("Go?", CONFIRM))
            return "x"

        @server.tool("numbers_file", description="d", input_schema=schema(n={"type": "number"}),
                     files={"doc": FileSpec(accept=("text/plain",), max_size=10)})  # fmt: skip
        async def numbers_file(call):
            fx.started.append("numbers_file")
            return "x"

        builder = StateGraph(GState)
        builder.add_node("n", lambda s: fx.runs.append("graph") or {})
        builder.add_edge(START, "n")
        builder.add_edge("n", END)
        server.graph_tool(
            "numbers_graph", builder, description="d", input_schema=schema(n={"type": "number"}), task=False
        )
        async with serving(server) as rpc:
            for name in ("numbers", "numbers_file", "numbers_graph"):
                r = await raw_call(rpc, name, f'{{"n": {number}}}')
                assert r.status_code == 200, (name, r.text)
                result = r.json()["result"]
                assert result["isError"] is True and result["resultType"] == "complete", (name, result)
                assert "number that JSON cannot represent" in text(result), (name, result)
                assert "requestState" not in result and "uploads" not in result
            assert fx.started == [] and fx.runs == []
            assert checkpoint_rows(tmp_path) == 0 and task_rows(tmp_path) == 0

    anyio.run(main)


def versioned_server(
    tmp_path, version, change, events, *, task=True, stop=None, clock=time.time, schema=None
):
    srv = mk(tmp_path, clock=clock)
    graph = StateGraph(GState)

    def draft(state):
        events.append("draft")
        return {}

    def review(state):
        events.append("review")
        if stop:
            stop()
        if change != "no-question":
            ask_user(FormRequest("Name?", NAME_FORM))
        return {"name": "reviewed"}

    def publish(state):
        events.append("publish")
        return {"done": state.get("name", "skipped")}

    graph.add_node("draft", draft)
    graph.add_node("publish", publish)
    graph.add_edge(START, "draft")
    if change == "removed":
        graph.add_edge("draft", "publish")
    else:
        name = "renamed" if change == "renamed" else "review"
        graph.add_node(name, review)
        graph.add_edge("draft", name)
        graph.add_edge(name, "publish")
    graph.add_edge("publish", END)
    options = {}
    if version is not None and "graph_version" in inspect.signature(srv.graph_tool).parameters:
        options["graph_version"] = version
    srv.graph_tool("g", graph, description="Example", input_schema=schema or {"type": "object"},
                   task=task, **options)
    return srv


@pytest.mark.parametrize("task", [False, True], ids=["inline", "task"])
@pytest.mark.parametrize("change", ["renamed", "removed"])
@pytest.mark.parametrize("original,current", [("v1", "v2"), (None, "v2"), ("v1", None)])
def test_graph_version_holds_and_restores_question(
    tmp_path, caplog, monkeypatch, task, change, original, current
):
    events = []
    arguments = {"topic": SECRET}
    watch_logs(caplog)
    constructor = server_module.GraphRunner

    # A wrapper need not expose a version. The registration still owns the deployment decision.
    def wrapped(*args, **kwargs):
        runner = constructor(*args, **kwargs)
        return SimpleNamespace(
            advance=runner.advance, delete=runner.delete, _checkpointer=runner._checkpointer
        )

    monkeypatch.setattr(server_module, "GraphRunner", wrapped)

    async def main():
        async with serving(versioned_server(tmp_path, original, "", events, task=task)) as rpc:
            first = await rpc.ok("g", arguments)
            if task:
                task_id = first["taskId"]
                first = await poll(rpc, task_id, "input_required")
            answers = {next(iter(first["inputRequests"])): accept(name=SECRET)}

        async with serving(versioned_server(tmp_path, current, change, events, task=task)) as rpc:
            if task:
                held = (await rpc.task("tasks/get", task_id)).json()["result"]
                reply = (await rpc.task("tasks/update", task_id, inputResponses=answers)).json()
                if "result" in reply:  # On main the answer instead completes the incompatible graph.
                    completed = await poll(rpc, task_id, "completed")
                    pytest.fail(f"unexpected completion: {completed['result']['isError']=}")
                assert held["status"] == "input_required" and "result" not in held
                assert reply["error"]["message"] == held["statusMessage"]
            else:
                reply = (await rpc.tool("g", arguments, state=first["requestState"], answers=answers)).json()
            assert reply.get("result", {}).get("isError") is not False
            assert "graph version" in reply["error"]["message"]
            assert reply["error"]["data"] == {"retryable": True}
            assert SECRET not in json.dumps(reply) and SECRET not in caplog.text
            assert events == ["draft", "review"]

        async with serving(versioned_server(tmp_path, original, "", events, task=task)) as rpc:
            if task:
                assert "result" in (await rpc.task("tasks/update", task_id, inputResponses=answers)).json()
                result = (await poll(rpc, task_id, "completed"))["result"]
            else:
                result = await rpc.ok("g", arguments, state=first["requestState"], answers=answers)
            assert result["structuredContent"]["done"] == "reviewed"
        if task:
            async with serving(versioned_server(tmp_path, "v2", change, events)) as rpc:
                assert (await poll(rpc, task_id, "completed"))["result"] == result
        assert events == ["draft", "review", "review", "publish"]

    anyio.run(main)


def test_graph_version_holds_working_task_after_sigkill(tmp_path):
    import signal
    import subprocess
    import sys

    # Killing inside review leaves the preceding sync checkpoint and the task lease on disk.
    script = """
import os, signal
from pathlib import Path
from test_server import anyio, serving, versioned_server

async def run():
    def stop():
        Path("entered").touch()
        os.kill(os.getpid(), signal.SIGKILL)
    server = versioned_server(Path("."), "v1", "no-question", [], stop=stop, clock=lambda: 1000)
    async with serving(server) as rpc:
        await rpc.ok("g", {"topic": "example"})
        await anyio.sleep_forever()

anyio.run(run)
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(Path(__file__).resolve().parent),
                                                      os.environ.get("PYTHONPATH", ""))))
    child = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, timeout=20)
    assert child.returncode == -signal.SIGKILL and (tmp_path / "entered").exists()
    with sqlite3.connect(tmp_path / "d" / "tasks.db") as db:
        (task_id,) = db.execute("SELECT task_id FROM tasks").fetchone()
    events = []

    async def main():
        changed = versioned_server(tmp_path, "v2", "renamed", events, clock=lambda: 1100)
        async with serving(changed) as rpc:
            await changed._tasks._claim_available()  # include a real recovery pass before polling
            held = (await rpc.task("tasks/get", task_id)).json()["result"]
            if "statusMessage" not in held:
                completed = await poll(rpc, task_id, "completed")
                pytest.fail(f"unexpected completion: {completed['result']['isError']=}")
            assert held["status"] == "working" and "graph version" in held["statusMessage"]
            assert "result" not in held and not events
        original = versioned_server(tmp_path, "v1", "no-question", events, clock=lambda: 1100)
        async with serving(original) as rpc:
            result = (await poll(rpc, task_id, "completed"))["result"]
            assert result["structuredContent"]["done"] == "reviewed"
        assert events == ["review", "publish"]

    anyio.run(main)


@pytest.mark.parametrize("version", ["", "   ", 3, False, "\ud83d\ude00", "\ud800"])
def test_graph_version_requires_nonempty_text(tmp_path, version):
    from langgraph.checkpoint.memory import InMemorySaver

    from mcp_extensions_kit.graph import GraphRunner

    with pytest.raises((ValueError, TypeError), match="graph_version"):
        versioned_server(tmp_path, version, "", [])
    with pytest.raises((ValueError, TypeError), match="graph_version"):
        GraphRunner(StateGraph(GState), InMemorySaver(), name="g", graph_version=version)


async def observe_unversioned_restart(tmp_path, payload):
    from mcp_extensions_kit.contracts import CallInfo

    events = []
    server = versioned_server(tmp_path, None, "", events, clock=lambda: 1000)
    args = {"topic": "example"}
    async with serving(server) as rpc:
        pending = await poll(rpc, "example-task", "input_required")
        key = next(iter(pending["inputRequests"]))
        await rpc.task("tasks/update", "example-task", inputResponses={key: accept(name="yes")})
        complete = await poll(rpc, "example-task", "completed")
        state = server._codec.seal(
            server_module.GRAPH_PURPOSE, payload,
            binding=CallInfo("g", args, "anonymous").binding, expires_at=payload["exp"],
        )
        inline = rpc.as_(caps={"elicitation": {"form": {}}})
        inline_key = next(iter(payload["pending"]))
        result = await inline.ok("g", args, state=state, answers={inline_key: accept(name="yes")})
        replay = error(await inline.tool("g", args, state=state))
    with sqlite3.connect(tmp_path / "d" / "tasks.db") as db:
        task_dump = list(db.iterdump())
    return {"pending": pending, "complete": complete, "inline": result, "replay": replay,
            "events": events, "task_dump": task_dump}


def test_unversioned_restart_matches_main_database(tmp_path, caplog):
    """Both DBs, the pre-seal payload and observations came from main 95a5ec6, at clock=1000."""
    import gzip

    fixture = Path(__file__).with_name("fixtures") / "graph-main-95a5ec6.json.gz"
    with gzip.open(fixture, "rt") as file:
        baseline = json.load(file)
    directory = tmp_path / "d"
    directory.mkdir()
    for name, dump in baseline["databases"].items():
        with sqlite3.connect(directory / name) as db:
            db.executescript(dump)
    observed = anyio.run(observe_unversioned_restart, tmp_path, baseline["payload"])
    assert observed == baseline["observed"]
    assert not [r for r in caplog.records if r.name.startswith("mcp_extensions_kit") and r.levelno >= 30]

@pytest.mark.parametrize("version", [None, "v2"])
@pytest.mark.parametrize(("task", "strict"), [(False, True), (True, True), (True, False)])
def test_inline_version_hold_before_changed_schema(tmp_path, version, task, strict):
    args = {"topic": "example"}
    events = []

    async def main():
        async with serving(versioned_server(tmp_path, "v1", "", events, task=False)) as rpc:
            first = await rpc.ok("g", args)
        retry = dict(state=first["requestState"], answers={question_key(first): accept(name="ok")})
        schema = {"type": "object", "required": ["new_required_field"]} if strict else None
        changed = versioned_server(tmp_path, version, "removed", events, task=task, schema=schema)
        async with serving(changed) as rpc:
            held = (await rpc.tool("g", args, **retry)).json()
            assert held.get("error", {}).get("data") == {"retryable": True}
            assert held["error"]["code"] == (-32602 if version is None else -32000)
            assert events == ["draft", "review"]
        async with serving(versioned_server(tmp_path, "v1", "", events, task=False)) as rpc:
            assert (await rpc.ok("g", args, **retry))["structuredContent"]["done"] == "reviewed"
        assert events == ["draft", "review", "review", "publish"]

    anyio.run(main)
