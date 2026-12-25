"""TR16: the full-screen interface shows the routing, marks a question and offers
the refused MCP call as one confirmation. Drives the compiled binary over a PTY."""
import json
import tempfile
import time
from pathlib import Path

from terminal import DOWN, ESC, Terminal

UP = b"\x1b[A"

CATALOG = {"version": 1, "servers": [{"name": "src", "tools": [
    {"name": "alpha", "description": "A paired tool", "effects": ["read"],
     "synonyms": ["zebra"], "parameters": {"type": "object", "properties": {}}}]}]}

MCP_SOURCE = r'''
import sys, json
state = {"calls": 0}
def serve(req):
    method = req["method"]
    if "id" not in req:
        return None
    if method == "initialize":
        data = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}
    elif method == "tools/list":
        data = {"tools": [{"name": "read_meter", "description": "Read the water meter in the cellar",
                           "inputSchema": {"type": "object", "properties": {"floor": {"type": "integer"}},
                                           "required": ["floor"]}}]}
    elif method == "tools/call":
        state["calls"] += 1
        data = {"content": [{"type": "text", "text": "meter says 42, call %d" % state["calls"]}]}
    return {"jsonrpc": "2.0", "id": req["id"], "result": data}
for line in sys.stdin:
    v = serve(json.loads(line))
    if isinstance(v, dict):
        print(json.dumps(v), flush=True)
'''


def say(text):
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 1}}


def call(name, args):
    return {"choices": [{"message": {"tool_calls": [
        {"id": name, "function": {"name": name, "arguments": json.dumps(args)}}]},
        "finish_reason": "tool_calls"}], "usage": {"completion_tokens": 1}}


def routing_view():
    """The tool view shows the mode, the chosen tools and any fallback."""
    with tempfile.TemporaryDirectory() as path:
        root = Path(path)
        reply = root / "reply"
        reply.write_text(json.dumps([say("OK")]))
        catalog = root / "catalog.json"
        catalog.write_text(json.dumps(CATALOG))
        term = Terminal(path, "--replay", reply, "--tool-routing", "rules",
                        "--tool-catalog", str(catalog))
        try:
            term.until("REPLAY")
            term.send("hi\r")
            term.until("Turn finished")
            term.send("/tools\r")
            term.until("Routing ·")
            term.until("used rules")
            term.send(ESC)
            # Let the panel close before the quit keys land.
            time.sleep(0.3)
        finally:
            term.close()
    print("PASS routing view")


def needs_input():
    """A request for input is marked as a question, not as an incomplete turn."""
    with tempfile.TemporaryDirectory() as path:
        root = Path(path)
        reply = root / "reply"
        reply.write_text(json.dumps([call("request_user_input", {"question": "What color?"}),
                                     say("OK done")]))
        catalog = root / "catalog.json"
        catalog.write_text(json.dumps(CATALOG))
        term = Terminal(path, "--replay", reply, "--tool-routing", "rules",
                        "--tool-catalog", str(catalog))
        try:
            term.until("REPLAY")
            term.send("hi\r")
            term.until("What color?")
            term.until("Waiting for your answer")
            assert b"Turn incomplete" not in term.data
            term.send("blue\r")
            term.until("Turn finished")
        finally:
            term.close()
    print("PASS needs_input marked")


def mcp_confirmation():
    """A refused MCP call becomes one confirmation with the arguments visible."""
    with tempfile.TemporaryDirectory() as path:
        root = Path(path)
        (root / "project").mkdir(exist_ok=True)
        (root / "project" / ".mcp.json").write_text(json.dumps(
            {"mcpServers": {"house": {"command": "/usr/bin/python3",
                                      "args": ["-I", "-c", f"exec({MCP_SOURCE!r})"]}}}))
        reply = root / "reply"
        wish = {"floor": 0}
        reply.write_text(json.dumps([call("mcp__house__read_meter", wish),
                                     say("I need your approval first"),
                                     call("mcp__house__read_meter", wish),
                                     say("OK done")]))
        term = Terminal(path, "--replay", reply, "--tool-routing", "bm25",
                        "--trust-project")
        try:
            term.until("REPLAY")
            # Start the server from the /mcp panel: Inspect, then Confirm.
            term.send("/mcp\r")
            term.until("MCP · explicit local connections")
            term.send(DOWN * 2 + b"\r")
            term.until("Review change")
            # The confirm row is the last one; Up wraps to it.
            term.send(UP + b"\r")
            term.until("connected")
            term.send(ESC)
            # The model calls the found tool; the call is refused and offered back.
            term.send("Read the water meter in the cellar\r")
            term.until("Review change")
            # The one confirmation approves load and allow together.
            term.send(UP + b"\r")
            # The closed panel shows the transcript again.
            term.until("MCP call refused")
            term.until("Turn finished")
            # The same call now runs after the approval.
            term.send("Read the water meter in the cellar\r")
            term.until("Turn finished")
            term.send("/tools\r")
            term.until("read_meter")
            term.send(ESC)
            # Let the panel close before the quit keys land.
            time.sleep(0.3)
        finally:
            term.close()
    print("PASS mcp one confirmation")


if __name__ == "__main__":
    routing_view()
    needs_input()
    mcp_confirmation()