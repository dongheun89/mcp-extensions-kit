"""Drive demo_server.py with raw MCP 2026-07-28 requests, one feature at a time."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import time

import httpx

BASE = f"http://127.0.0.1:{os.environ.get('DEMO_PORT', '8765')}"
CAPS = {
    "elicitation": {"form": {}},
    "extensions": {
        "io.modelcontextprotocol/tasks": {},
        "io.modelcontextprotocol/files": {"upload": {}, "download": {}},
    },
}


def rpc(http: httpx.Client, method: str, params: dict | None = None, name: str | None = None) -> dict:
    params = dict(params or {})
    params["_meta"] = {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientInfo": {"name": "demo-client", "version": "0.1"},
        "io.modelcontextprotocol/clientCapabilities": CAPS,
    }
    headers = {
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": "2026-07-28",
        "Mcp-Method": method,
    }
    if name is not None:
        headers["Mcp-Name"] = name
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    reply = http.post("/mcp", json=body, headers=headers).json()
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply["result"]


def call(http: httpx.Client, tool: str, arguments: dict, **extra) -> dict:
    return rpc(http, "tools/call", {"name": tool, "arguments": arguments, **extra}, name=tool)


def sha256(data: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def main() -> int:
    exit_status = 0
    with httpx.Client(base_url=BASE, timeout=30, trust_env=False) as http:
        print("== discover:", sorted(rpc(http, "server/discover")["capabilities"]["extensions"]))

        print("\n== Skills")
        skill = rpc(http, "skills/list")["skills"][0]
        for item in skill["resources"]:
            content = rpc(http, "resources/read", {"uri": item["uri"]}, name=item["uri"])["contents"][0]
            data = content["text"].encode() if "text" in content else base64.b64decode(content["blob"])
            ok = len(data) == item["size"] and "sha256:" + hashlib.sha256(data).hexdigest() == item["digest"]
            print(f"   {item['uri']}  size and digest match: {ok}")
            if not ok:
                exit_status = 1

        print("\n== Elicitation")
        first = call(http, "delete_project", {"name": "alpha"})
        key, question = next(iter(first["inputRequests"].items()))
        print("   question:", question["params"]["message"])
        answer = {key: {"action": "accept", "content": {"confirm": True}}}
        retry = {"requestState": first["requestState"], "inputResponses": answer}
        print("   result:", call(http, "delete_project", {"name": "alpha"}, **retry)["content"][0]["text"])
        try:
            call(http, "delete_project", {"name": "alpha"}, **retry)
        except RuntimeError as exc:
            print("   replay rejected:", exc.args[0]["code"])

        print("\n== Files")
        csv = b"name,team\nada,core\nlin,docs\n"
        meta = {"id": "f1", "name": "people.csv", "mimeType": "text/csv", "size": len(csv)}
        first = call(http, "summarize_csv", {"file": meta})
        target = first["uploads"][0]
        print("   first call:", first["resultType"])
        put = http.request(target.get("method", "PUT"), target["url"], content=csv, headers=target["headers"])
        print("   upload:", put.status_code)
        done = call(http, "summarize_csv", {"file": meta}, requestState=first["requestState"])
        print("   result:", done["content"][0]["text"])
        download = done["_meta"]["io.modelcontextprotocol/files"]["downloads"][0]
        data = http.get(download["url"]).content
        ok = len(data) == download["size"] and sha256(data) == download["digest"]["value"]
        print("   download matches size and digest:", ok)
        if not ok:
            exit_status = 1

        print("\n== Tasks with LangGraph")
        task = call(http, "plan_article", {"topic": "MCP"})
        task_id = task["taskId"]
        print("   created:", task["status"])
        while (state := rpc(http, "tasks/get", {"taskId": task_id}, name=task_id))["status"] == "working":
            time.sleep(0.2)
        key, question = next(iter(state["inputRequests"].items()))
        print("   status:", state["status"], "|", question["params"]["message"])
        answer = {key: {"action": "accept", "content": {"confirm": True}}}
        rpc(http, "tasks/update", {"taskId": task_id, "inputResponses": answer}, name=task_id)
        while (state := rpc(http, "tasks/get", {"taskId": task_id}, name=task_id))["status"] == "working":
            time.sleep(0.2)
        print("   status:", state["status"], "| result:", json.dumps(state["result"]["structuredContent"]))
    return exit_status


if __name__ == "__main__":
    raise SystemExit(main())
