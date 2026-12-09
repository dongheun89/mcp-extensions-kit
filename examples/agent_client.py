"""Preview an article outline and approve or decline it over MCP.

Run examples/demo_server.py first, then this client with a topic. The client prints the server's
question (the outline it asks about) to stderr and asks you to approve it. --decision approve or
--decision decline answers without asking: that is a scripted path, the question is still printed
but nobody reads it before the answer is sent. The final outline and decision go to stdout as JSON.
A failure is reported as one line naming the stage, never as a traceback.
"""

import argparse
import json
import sys
import time

import httpx
from demo_client import BASE, call, rpc

KNOWN_STATUSES = ("working", "input_required", "completed", "failed", "cancelled")


class StageError(Exception):
    """A failure in one stage. It carries only safe details: no request state, no server text."""

    def __init__(self, stage, kind, detail):
        super().__init__(f"stage={stage} kind={kind} detail={detail}")


def run_stage(stage, step, *args):
    """Run one stage and turn any failure into a StageError that names it."""
    try:
        return step(*args)
    except StageError:
        raise
    except httpx.TransportError as exc:
        raise StageError(stage, "transport", type(exc).__name__) from None
    except TimeoutError:
        raise StageError(stage, "timeout", "deadline passed") from None
    except json.JSONDecodeError:
        raise StageError(stage, "protocol", "reply is not JSON") from None
    except RuntimeError as exc:  # demo_client.rpc raises this with the JSON-RPC error object
        error = exc.args[0] if exc.args else None
        code = error.get("code") if isinstance(error, dict) else None
        raise StageError(stage, "protocol", f"code {code}" if isinstance(code, int) else "error") from None
    except (ValueError, KeyError, TypeError, AttributeError, StopIteration):
        raise StageError(stage, "result-shape", "unexpected reply") from None


def safe_status(state):
    status = state.get("status")
    if status not in KNOWN_STATUSES:
        return "unknown"
    code = (state.get("error") or {}).get("code") if status == "failed" else None
    return f"{status} code {code}" if isinstance(code, int) else status


def wait_for_task(http, task_id, timeout=10):
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("timed out waiting for task")
        result = rpc(http, "tasks/get", {"taskId": task_id}, name=task_id)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("timed out waiting for task")
        status = result.get("status") if isinstance(result, dict) else None
        if not isinstance(status, str):
            raise ValueError("missing or invalid status")
        if status != "working":
            return result
        time.sleep(min(0.2, remaining))


def create_task(http, topic):
    task_id = call(http, "plan_article", {"topic": topic})["taskId"]
    if not isinstance(task_id, str):
        raise ValueError("invalid task id")
    return task_id


def wait_for_question(http, task_id):
    state = wait_for_task(http, task_id)
    if state["status"] != "input_required":
        raise StageError("poll", "status", safe_status(state))
    (question_id, request), *rest = state["inputRequests"].items()
    params = request["params"]
    if rest or params["mode"] != "form" or not isinstance(params["message"], str):
        raise ValueError("expected one form question")
    return question_id, params["message"]


def review_task(http, task_id, question_id, approved):
    if approved:
        response = {"action": "accept", "content": {"confirm": True}}
    else:
        response = {"action": "decline"}
    return rpc(
        http, "tasks/update", {"taskId": task_id, "inputResponses": {question_id: response}}, name=task_id
    )


def read_result(http, task_id):
    state = wait_for_task(http, task_id)
    if state["status"] != "completed":
        raise StageError("read result", "status", safe_status(state))
    result = state["result"]
    if result.get("isError"):
        raise StageError("read result", "status", "tool error")
    content = result["structuredContent"]
    if not isinstance(content, dict):
        raise ValueError("structuredContent is not an object")
    return content


def ask_person():
    print("Approve? [y/N] ", end="", file=sys.stderr, flush=True)
    return sys.stdin.readline().strip().lower() in ("y", "yes")


def run(http, topic, approved=None):
    """Run every stage. approved=None asks the person after showing the question."""
    run_stage("connect", rpc, http, "server/discover")
    task_id = run_stage("create task", create_task, http, topic)
    question_id, question = run_stage("poll", wait_for_question, http, task_id)
    print(f"Server asks: {question}", file=sys.stderr)
    if approved is None:
        approved = ask_person()
    run_stage("answer", review_task, http, task_id, question_id, approved)
    return run_stage("read result", read_result, http, task_id)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("topic")
    parser.add_argument(
        "--decision",
        choices=("approve", "decline"),
        help="scripted answer: sent without asking, after the question is printed",
    )
    args = parser.parse_args()
    approved = None if args.decision is None else args.decision == "approve"
    try:
        # httpx parses the URL here, so a DEMO_PORT that is not a port fails before any stage runs
        try:
            client = httpx.Client(base_url=BASE, timeout=3, trust_env=False)
        except httpx.InvalidURL:
            raise StageError("connect", "config", "DEMO_PORT is not a valid port") from None
        with client as http:
            content = run(http, args.topic, approved)
    except StageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(content))
    return 0


if __name__ == "__main__":
    sys.exit(main())
