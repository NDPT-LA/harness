import json
import os
import threading
import time

from fakes import FakeClient, claude, resp, text, tool_use

from harness.acp import AcpServer
from harness.agent import Agent
from harness.hooks import HookManager
from harness.permissions import PermissionPolicy
from harness.tools.builtin import LocalShell, Workspace, default_registry
from harness.tools.todo import TodoList, todo_tool


class Editor:
    """The client side: writes requests into the server, reads its messages."""

    def __init__(self, scripts, answer="allow"):
        r1, w1 = os.pipe()
        r2, w2 = os.pipe()
        self.to_server = os.fdopen(w1, "w")
        self.from_server = os.fdopen(r2)
        self.answer = answer
        self.updates, self.permissions, self.responses = [], [], {}
        scripts = iter(scripts)

        def make(cwd, approver, on_delta, install):
            hooks = HookManager()
            tools = default_registry(Workspace(cwd), LocalShell())
            tools.register(todo_tool(TodoList()))
            agent = Agent(claude(FakeClient(*next(scripts))), tools, hooks=hooks,
                          approver=PermissionPolicy().approver(approver), on_delta=on_delta)
            install(hooks)
            return agent

        server = AcpServer(make, os.fdopen(r1), os.fdopen(w2, "w"))
        threading.Thread(target=server.serve, daemon=True).start()
        threading.Thread(target=self._read, daemon=True).start()
        self._id = 0

    def _read(self):
        for line in self.from_server:
            msg = json.loads(line)
            if msg.get("method") == "session/update":
                self.updates.append(msg["params"]["update"])
            elif msg.get("method") == "session/request_permission":
                self.permissions.append(msg["params"])
                outcome = {"outcome": "selected", "optionId": self.answer} if self.answer else {"outcome": "cancelled"}
                self.send({"id": msg["id"], "result": {"outcome": outcome}})
            elif "id" in msg:
                self.responses[msg["id"]] = msg

    def send(self, msg):
        self.to_server.write(json.dumps({"jsonrpc": "2.0", **msg}) + "\n")
        self.to_server.flush()

    def call(self, method, params, wait=10.0):
        self._id += 1
        rid = self._id
        self.send({"id": rid, "method": method, "params": params})
        end = time.time() + wait
        while rid not in self.responses and time.time() < end:
            time.sleep(0.02)
        return self.responses.get(rid)


def test_initialize_and_a_prompt_turn_with_an_approved_edit(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    ed = Editor([[
        resp("tool_use", tool_use("t1", "edit_file", {"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"})),
        resp("end_turn", text("Set x to 2.")),
    ]])
    init = ed.call("initialize", {"protocolVersion": 1, "clientCapabilities": {}})["result"]
    assert init["protocolVersion"] == 1 and init["agentCapabilities"]["promptCapabilities"]["embeddedContext"]
    sid = ed.call("session/new", {"cwd": str(tmp_path), "mcpServers": []})["result"]["sessionId"]
    res = ed.call("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "set x to 2"}]})
    assert res["result"] == {"stopReason": "end_turn"}
    assert (tmp_path / "a.py").read_text() == "x = 2\n"
    perm = ed.permissions[0]
    diff = perm["toolCall"]["content"][0]
    assert diff == {"type": "diff", "path": str((tmp_path / "a.py").resolve()), "oldText": "x = 1\n", "newText": "x = 2\n"}
    assert {o["kind"] for o in perm["options"]} == {"allow_once", "allow_always", "reject_once"}
    kinds = [u["sessionUpdate"] for u in ed.updates]
    assert kinds[:3] == ["tool_call", "tool_call_update", "tool_call_update"]
    assert ed.updates[0]["kind"] == "edit" and ed.updates[0]["status"] == "pending"
    assert ed.updates[2]["status"] == "completed"
    assert "".join(u["content"]["text"] for u in ed.updates if u["sessionUpdate"] == "agent_message_chunk") \
        == "Set x to 2."


def test_rejected_and_cancelled_permissions_do_not_run(tmp_path):
    for answer in ("reject", None):
        (tmp_path / "a.py").write_text("x = 1\n")
        ed = Editor([[resp("tool_use", tool_use("t1", "write_file", {"path": "a.py", "content": "boom"})),
                      resp("end_turn", text("ok"))]], answer=answer)
        ed.call("initialize", {"protocolVersion": 1})
        sid = ed.call("session/new", {"cwd": str(tmp_path), "mcpServers": []})["result"]["sessionId"]
        ed.call("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "go"}]})
        assert (tmp_path / "a.py").read_text() == "x = 1\n"
        assert any(u.get("status") == "failed" for u in ed.updates)


def test_plan_updates_and_cancel(tmp_path):
    plan = {"items": [{"text": "read", "status": "done"}, {"text": "sleep", "status": "in_progress"}]}
    ed = Editor([[resp("tool_use", tool_use("t1", "todo_write", plan)),
                  resp("tool_use", tool_use("t2", "run_shell", {"command": "sleep 30", "timeout_s": 60})),
                  resp("end_turn", text("never"))]], answer="allow")
    ed.call("initialize", {"protocolVersion": 1})
    sid = ed.call("session/new", {"cwd": str(tmp_path), "mcpServers": []})["result"]["sessionId"]
    threading.Timer(1.0, lambda: ed.send({"method": "session/cancel", "params": {"sessionId": sid}})).start()
    res = ed.call("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "go"}]}, wait=15)
    assert res["result"] == {"stopReason": "cancelled"}
    p = next(u for u in ed.updates if u["sessionUpdate"] == "plan")
    assert p["entries"] == [{"content": "read", "priority": "medium", "status": "completed"},
                            {"content": "sleep", "priority": "medium", "status": "in_progress"}]


def test_errors_are_json_rpc_errors(tmp_path):
    ed = Editor([])
    assert ed.call("nope", {})["error"]["code"] == -32601
    assert ed.call("session/prompt", {"sessionId": "missing", "prompt": []})["error"]["code"] == -32602
