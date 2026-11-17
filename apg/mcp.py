"""MCP server on stdio (F4): remember, search, lessons."""
import json, os, sqlite3, sys
from . import agents as A, memory
from .core import ApgError, config

TOOLS = [
    {"name": "remember", "description": "Log a task outcome as an episode in apg memory. Call after finishing a task.",
     "inputSchema": {"type": "object", "required": ["task", "result"], "properties": {
         "task": {"type": "string", "description": "What the task was"},
         "result": {"type": "string", "enum": ["pass", "fail"]},
         "cause": {"type": "string", "description": "Failure: root cause in one line. Pass: what made it work, if notable"},
         "context": {"type": "string", "description": "Repo, files, environment"},
         "actions": {"type": "string", "description": "What was tried"},
         "agent": {"type": "string", "description": "Agent or CLI name"}}}},
    {"name": "search", "description": "Search past episodes (failures and successes) by keywords. Call before a non-trivial task.",
     "inputSchema": {"type": "object", "required": ["query"], "properties": {
         "query": {"type": "string"}, "limit": {"type": "integer", "default": 10}}}},
    {"name": "lessons", "description": "Show the promoted lessons (rules, skills, checks) of the active apg agent.",
     "inputSchema": {"type": "object", "properties": {}}},
]


def call(name, args):
    if name == "remember":
        allowed = {"task", "result", "cause", "context", "actions", "agent"}
        return f"saved episode {memory.remember(**{k: str(v) for k, v in args.items() if k in allowed})}"
    if name == "search":
        return json.dumps(memory.search(args.get("query", ""), args.get("limit", 10)), indent=1)
    if name == "lessons":
        agent = config().get("active_agent")
        return A.render(A.need(agent), str(A.adir(agent))) if agent else "no active agent"
    raise ApgError(f"unknown tool {name}")


def serve(stdin=sys.stdin, stdout=sys.stdout):
    def send(obj):
        stdout.write(json.dumps({"jsonrpc": "2.0", **obj}) + "\n")
        stdout.flush()
    for line in stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            send({"id": None, "error": {"code": -32700, "message": "parse error"}})
            continue
        mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
        if mid is None:
            continue  # notification
        if method == "initialize":
            res = {"protocolVersion": params.get("protocolVersion", "2025-06-18"),
                   "capabilities": {"tools": {}}, "serverInfo": {"name": "apg", "version": "1.0"}}
        elif method == "ping":
            res = {}
        elif method == "tools/list":
            res = {"tools": TOOLS}
        elif method == "tools/call":
            try:
                res = {"content": [{"type": "text", "text": call(params.get("name"), params.get("arguments") or {})}]}
            except (ApgError, ValueError, TypeError, sqlite3.Error) as e:
                res = {"content": [{"type": "text", "text": str(e)}], "isError": True}
        else:
            send({"id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}})
            continue
        send({"id": mid, "result": res})
