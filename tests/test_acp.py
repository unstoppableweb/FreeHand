"""ACP is tested through its real stdio entry point, with offline providers and MCP servers."""
from __future__ import annotations

import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
import time

import pytest

from fakes import FakeResponses, call, say
from freehand import session


class Peer:
    def __init__(self):
        env = {k: v for k, v in os.environ.items()
               if not any(s in k for s in ("TOKEN", "API_KEY", "SECRET", "FREEHAND_SESSION"))}
        env["ACP_TEST_KEY"] = "offline-test"
        self.proc = subprocess.Popen([sys.executable, "-m", "freehand", "acp"], env=env,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.inbox = queue.Queue()
        self.seen = []
        self.n = 0
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.proc.stdout:
            try:
                self.inbox.put(json.loads(line))
            except ValueError:
                self.inbox.put({"invalid_stdout": line.decode(errors="replace")})
        self.inbox.put({"eof": True})

    def send(self, method, params=None, *, notification=False):
        self.n += 1
        msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notification:
            msg["id"] = self.n
        self.proc.stdin.write((json.dumps(msg) + "\n").encode())
        self.proc.stdin.flush()
        return self.n

    def until(self, predicate, timeout=15):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            msg = self.inbox.get(timeout=max(.01, deadline - time.monotonic()))
            self.seen.append(msg)
            assert not msg.get("invalid_stdout"), msg
            assert not msg.get("eof"), self.proc.stderr.read().decode()
            if predicate(msg):
                return msg
        raise AssertionError("ACP response did not arrive")

    def response(self, rid):
        return self.until(lambda m: m.get("id") == rid)

    def request(self, method, params=None):
        msg = self.response(self.send(method, params))
        assert "error" not in msg, msg
        return msg["result"]

    def initialize(self):
        return self.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})

    def new(self, cwd, servers=None):
        return self.request("session/new", {"cwd": str(cwd), "mcpServers": servers or []})["sessionId"]

    def prompt(self, sid, text, **extra):
        return self.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": text}], **extra})

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
                raise AssertionError("ACP did not stop on EOF")
        err = self.proc.stderr.read().decode()
        assert "Traceback" not in err, err
        assert self.proc.returncode == 0, err


@pytest.fixture
def peers():
    made = []

    def make():
        peer = Peer()
        made.append(peer)
        return peer

    yield make
    for peer in made:
        peer.close()


def configure(srv):
    session.write_settings({"api_base": srv.url, "provider": "openai-responses", "api_key_env": "ACP_TEST_KEY",
                            "model": "offline", "session_titles": "off"})


def updates(peer, kind):
    return [m["params"]["update"] for m in peer.seen if m.get("method") == "session/update"
            and m["params"]["update"]["sessionUpdate"] == kind]


def test_initialize_validation_and_stdout(peers, tmp_path):
    peer = peers()
    early = peer.response(peer.send("session/new", {"cwd": str(tmp_path), "mcpServers": []}))
    assert early["error"]["code"] == -32600
    hello = peer.initialize()
    assert hello["protocolVersion"] == 1
    assert hello["agentCapabilities"]["loadSession"]
    assert hello["agentCapabilities"]["mcpCapabilities"] == {"http": True, "sse": False}
    assert peer.response(peer.send("not/a/method"))["error"]["code"] == -32601
    for params in ({"cwd": ".", "mcpServers": []}, {"cwd": str(tmp_path), "mcpServers": [{}]}):
        assert peer.response(peer.send("session/new", params))["error"]["code"] == -32602
    sid = peer.new(tmp_path)
    assert (session.sessions_dir() / sid / "config.json").is_file()
    assert not json.loads((session.sessions_dir() / sid / "config.json").read_text())["project_instructions"]


def test_prompt_bash_stream_and_reload(peers, tmp_path):
    srv = FakeResponses([[call("bash", 1, command="printf acp-demo > result.txt; printf running")],
                         [say("Done ✓")], [say("Resumed")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        assert peer.response(peer.prompt(sid, "write a file"))["result"] == {"stopReason": "end_turn"}
        assert (tmp_path / "result.txt").read_text() == "acp-demo"
        assert "Done ✓" in "".join(u["content"]["text"] for u in updates(peer, "agent_message_chunk"))
        starts = updates(peer, "tool_call")
        ends = updates(peer, "tool_call_update")
        assert starts[0]["kind"] == "execute"
        assert ends[-1]["toolCallId"] == starts[0]["toolCallId"] and ends[-1]["status"] == "completed"
        peer.close()
        resumed = peers()
        resumed.initialize()
        resumed.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert updates(resumed, "user_message_chunk") and updates(resumed, "tool_call")
        assert len(srv.requests) == 2
        assert resumed.response(resumed.prompt(sid, "continue"))["result"]["stopReason"] == "end_turn"
        assert len(srv.requests) == 3
    finally:
        srv.close()


def test_cancel_running_command_and_continue(peers, tmp_path):
    command = "echo $$ > command.pid; printf started; sleep 20; touch should-not-exist"
    srv = FakeResponses([[call("bash", 1, command=command)], [say("Again")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "wait")
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")
        peer.until(lambda m: any(c.get("content", {}).get("text") == "started"
                                 for c in m.get("params", {}).get("update", {}).get("content", [])
                                 if isinstance(c, dict)))
        pid = int((tmp_path / "command.pid").read_text())
        os.kill(pid, 0)
        busy = peer.response(peer.prompt(sid, "must not steer"))
        assert "error" in busy
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert peer.response(rid)["result"] == {"stopReason": "cancelled"}
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert not (tmp_path / "should-not-exist").exists()
        assert peer.response(peer.prompt(sid, "continue"))["result"]["stopReason"] == "end_turn"
    finally:
        srv.close()


def test_session_mcp_stdio_is_real_private_and_literal(peers, tmp_path, monkeypatch):
    import shlex
    from test_mcp import STDIO_SERVER
    script = tmp_path / "mcp.py"
    script.write_text(STDIO_SERVER)
    # The host's literal ${...} must not be expanded using the agent's environment.
    monkeypatch.setenv("LOCAL_VALUE", "must-not-expand")
    command = session.own_command() + ' mcp call host echo ' + shlex.quote('{"text": "from ACP"}')
    srv = FakeResponses([[call("bash", 1, command=command)], [say("Called host")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path, [{"name": "host", "command": sys.executable, "args": [str(script)],
                                   "env": [{"name": "FAKE_TOKEN", "value": "${LOCAL_VALUE}"}]}])
        assert peer.response(peer.prompt(sid, "use host"))["result"]["stopReason"] == "end_turn"
        output = next(i["output"] for i in srv.requests[1]["input"] if i.get("type") == "function_call_output")
        assert "from ACP | roots: -32601 | token: ${LOCAL_VALUE}" in output
        initial = srv.requests[0]["input"][0]["content"][0]["text"]
        assert "\n- host\n" in initial and "FAKE_TOKEN" not in initial
        assert [t["name"] for t in srv.requests[0]["tools"]] == ["bash"]
        directory = session.sessions_dir() / sid
        assert "FAKE_TOKEN" not in (directory / "config.json").read_text()
        assert "FAKE_TOKEN" not in (directory / ".state/acp-mcp.json").read_text()
        assert "mcp_servers" not in session.load_settings()
        peer.close()
        env = {**os.environ, "FREEHAND_SESSION": str(directory)}
        result = subprocess.run([sys.executable, "-m", "freehand", "mcp", "tools", "host"],
                                env=env, capture_output=True, timeout=5)
        assert result.returncode == 1 and b"reconnect" in result.stderr
    finally:
        srv.close()


def test_image_and_embedded_context_survive_reload(peers, tmp_path):
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    srv = FakeResponses([[say("Saw context")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        blocks = [{"type": "image", "mimeType": "image/png", "data": png},
                  {"type": "resource", "resource": {"uri": "file:///demo.py", "text": "print('demo')"}},
                  {"type": "resource_link", "uri": "file:///reference.md", "name": "reference"}]
        peer.request("session/prompt", {"sessionId": sid, "prompt": blocks})
        parts = srv.requests[0]["input"][0]["content"]
        assert any(p["type"] == "input_image" for p in parts)
        assert "print('demo')" in parts[0]["text"] and "file:///reference.md" in parts[0]["text"]
        peer.close()
        peer = peers()
        peer.initialize()
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert any(u["content"].get("data") == png for u in updates(peer, "user_message_chunk"))
    finally:
        srv.close()


def test_load_refreshes_only_session_mcp_names(peers, tmp_path):
    srv = FakeResponses([[say("First")], [say("Second")], [say("Third")]])
    configure(srv)
    before = session.settings_path().read_bytes()
    spec = {"name": "old", "command": sys.executable, "args": ["-c", "pass"], "env": []}
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path, [spec])
        peer.response(peer.prompt(sid, "one"))
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path),
                                      "mcpServers": [{**spec, "name": "new"}]})
        peer.response(peer.prompt(sid, "two"))
        latest = [i for i in srv.requests[1]["input"] if i.get("role") == "user"][-1]["content"][0]["text"]
        assert "\n- new\n" in latest and "\n- old\n" not in latest and latest.endswith("two")
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        peer.response(peer.prompt(sid, "three"))
        latest = [i for i in srv.requests[2]["input"] if i.get("role") == "user"][-1]["content"][0]["text"]
        assert "No MCP servers." in latest and latest.endswith("three")
        assert session.settings_path().read_bytes() == before
    finally:
        srv.close()


def test_load_replays_a_history_longer_than_the_output_queue(peers, tmp_path):
    peer = peers()
    peer.initialize()
    sid = peer.new(tmp_path)
    peer.close()
    turns = 150                      # 300 replayed messages, more than the 128 the output queue holds at once
    with open(session.sessions_dir() / sid / "log" / "journal.jsonl", "a", encoding="utf-8") as f:
        for n in range(turns):
            f.write(json.dumps({"kind": "user", "text": f"question {n}"}) + "\n")
            f.write(json.dumps({"kind": "assistant", "text": f"answer {n}"}) + "\n")
    resumed = peers()
    resumed.initialize()
    assert resumed.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []}) == {}
    asked = [u["content"]["text"] for u in updates(resumed, "user_message_chunk")]
    answered = [u["content"]["text"] for u in updates(resumed, "agent_message_chunk")]
    assert asked == [f"question {n}" for n in range(turns)]
    assert answered == [f"answer {n}" for n in range(turns)]


def test_prompt_rejects_bad_content_and_load_rejects_traversal(peers, tmp_path):
    peer = peers()
    peer.initialize()
    sid = peer.new(tmp_path)
    for blocks in ([], [{"type": "audio", "data": "AA==", "mimeType": "audio/wav"}],
                   [{"type": "image", "data": "not base64", "mimeType": "image/png"}],
                   [{"type": "text", "text": 1}], [{"type": "resource", "resource": {}}]):
        reply = peer.response(peer.send("session/prompt", {"sessionId": sid, "prompt": blocks}))
        assert reply["error"]["code"] == -32602
    for bad in ("../elsewhere", "..", "/tmp", "not-found"):
        reply = peer.response(peer.send("session/load", {"sessionId": bad, "cwd": str(tmp_path), "mcpServers": []}))
        assert reply["error"]["code"] == -32602
    reply = peer.response(peer.send("session/load", {"sessionId": sid, "cwd": "/tmp", "mcpServers": []}))
    assert reply["error"]["code"] == -32602
    assert peer.response(peer.prompt(sid, "no credentials"))["error"]["code"] == -32000


def test_cancel_model_wait_and_stream_then_continue(peers, tmp_path, monkeypatch):
    import fakes
    original = fakes.stream_events
    entered, release = threading.Event(), threading.Event()
    count = 0

    def streaming(resp):
        nonlocal count
        count += 1
        for event in original(resp):
            yield event
            if count == 1 and event["type"] == "response.output_text.delta":
                entered.set()
                release.wait(5)

    monkeypatch.setattr(fakes, "stream_events", streaming)
    srv = FakeResponses([[say("partial")], [say("complete")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "stream")
        assert entered.wait(3)
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("content", {}).get("text") == "partial")
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert peer.response(rid)["result"]["stopReason"] == "cancelled"
        release.set()
        assert peer.response(peer.prompt(sid, "again"))["result"]["stopReason"] == "end_turn"
    finally:
        release.set()
        srv.close()


def test_eof_during_a_command_stops_it(peers, tmp_path):
    srv = FakeResponses([[call("bash", 1, command="sleep 20; touch should-not-exist")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        peer.prompt(sid, "wait")
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")
        peer.close()
        assert not (tmp_path / "should-not-exist").exists()
    finally:
        srv.close()


def test_two_prompts_run_concurrently_with_distinct_cwds_and_mcp(peers, tmp_path):
    from test_acp_mcp import http_server
    barrier = threading.Barrier(2)
    command = session.own_command() + ' mcp call host echo "{}"; pwd > cwd.txt'

    def first(_):
        barrier.wait(4)
        return [call("bash", 1, command=command)]

    left, right = FakeResponses([first, [say("left finished")]]), FakeResponses([first, [say("right finished")]])
    a, b = tmp_path / "left", tmp_path / "right"
    a.mkdir()
    b.mkdir()
    try:
        peer = peers()
        peer.initialize()
        with http_server("left-only") as (spec1, _, _, _), http_server("right-only") as (spec2, _, _, _):
            configure(left)
            sid1 = peer.new(a, [spec1])
            configure(right)
            sid2 = peer.new(b, [spec2])
            r1, r2 = peer.prompt(sid1, "left"), peer.prompt(sid2, "right")
            pending = {r1, r2}
            while pending:
                msg = peer.until(lambda m: m.get("id") in pending)
                assert msg["result"]["stopReason"] == "end_turn"
                pending.remove(msg["id"])
            for provider, word, folder in ((left, "left-only", a), (right, "right-only", b)):
                output = next(i["output"] for i in provider.requests[1]["input"]
                              if i.get("type") == "function_call_output")
                assert word in output
                assert (folder / "cwd.txt").read_text().strip() == str(folder)
            assert {m["params"]["sessionId"] for m in peer.seen if m.get("method") == "session/update"} == {sid1, sid2}
    finally:
        left.close()
        right.close()


def test_bad_json_notifications_and_large_frame(peers):
    peer = peers()
    peer.proc.stdin.write(b'{bad json}\n[]\n')
    peer.proc.stdin.flush()
    assert peer.until(lambda m: m.get("error", {}).get("code") == -32700)["id"] is None
    assert peer.until(lambda m: m.get("error", {}).get("code") == -32600)["id"] is None
    peer.initialize()
    peer.send("unknown/notification", notification=True)
    peer.send("session/cancel", {"sessionId": "not-found"}, notification=True)
    before = len(peer.seen)
    assert peer.response(peer.send("unknown/request"))["error"]["code"] == -32601
    assert len(peer.seen) == before + 1
    peer.proc.stdin.write(b" " * (16 * 1024 * 1024 + 1))
    peer.proc.stdin.flush()
    assert peer.until(lambda m: m.get("error", {}).get("code") == -32600)["id"] is None
    peer.close()


def test_cancel_while_waiting_for_model_response(peers, tmp_path):
    entered, release = threading.Event(), threading.Event()

    def wait(_):
        entered.set()
        release.wait(5)
        return [say("late")]

    srv = FakeResponses([wait, [say("continued")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "wait for model")
        assert entered.wait(3)
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert peer.response(rid)["result"]["stopReason"] == "cancelled"
        release.set()
        assert peer.response(peer.prompt(sid, "continue"))["result"]["stopReason"] == "end_turn"
    finally:
        release.set()
        srv.close()


def test_a_client_that_does_not_read_stdout_cannot_hold_the_agent_open():
    env = {k: v for k, v in os.environ.items()
           if not any(s in k for s in ("TOKEN", "API_KEY", "SECRET", "FREEHAND_SESSION"))}
    proc = subprocess.Popen([sys.executable, "-m", "freehand", "acp"], env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        payload = b'{"jsonrpc":"2.0","id":1,"method":"unknown"}\n' * 2000
        try:
            proc.stdin.write(payload)
            proc.stdin.flush()
        except BrokenPipeError:
            pass
        assert proc.wait(8) == 0
        assert b"Traceback" not in proc.stderr.read()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def test_a_prompt_another_process_took_first_is_reported_as_not_sent(tmp_path):
    import fcntl
    from freehand import acp, control
    srv = FakeResponses([[say("sent the second time")]])
    configure(srv)
    out = []
    server = acp.Server(out.append)

    def ask(rid, method, params):
        server.receive(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}).encode())
        deadline = time.monotonic() + 10
        while not any(m.get("id") == rid for m in out):
            assert time.monotonic() < deadline, "ACP response did not arrive"
            time.sleep(.01)
        return next(m for m in out if m.get("id") == rid)

    try:
        ask(1, "initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = ask(2, "session/new", {"cwd": str(tmp_path), "mcpServers": []})["result"]["sessionId"]
        ctl = server.sessions[sid].ctl
        work = ctl.work

        def taken_first(*args):
            # another Freehand process takes the session after send() found it free and before the turn locks it
            ctl.work = work
            with open(ctl.dir / ".state" / "session.lock", "a+") as elsewhere:
                fcntl.flock(elsewhere, fcntl.LOCK_EX | fcntl.LOCK_NB)
                work(*args)

        ctl.work = taken_first
        prompt = {"sessionId": sid, "prompt": [{"type": "text", "text": "never recorded"}]}
        error = ask(3, "session/prompt", prompt)["error"]
        assert error["code"] == -32000 and "not sent" in error["message"]
        assert not srv.requests
        assert [e for e in control.history(ctl.dir) if e["type"] == "user"] == []
        ctl.worker.join(5)
        assert ask(4, "session/prompt", prompt)["result"] == {"stopReason": "end_turn"}
        assert [e["text"] for e in control.history(ctl.dir) if e["type"] == "user"] == ["never recorded"]
    finally:
        server.close()
        srv.close()


def test_a_sender_waiting_for_room_is_released_when_the_client_stops_reading(monkeypatch):
    from freehand import acp
    read_end, write_end = os.pipe()                    # a client that never reads: the pipe fills, then nothing moves
    monkeypatch.setattr(sys, "stdout", os.fdopen(write_end, "w"))
    monkeypatch.setattr(acp.Stdio, "STALL_S", .3)
    wire = acp.Stdio()
    # far more than the pipe and the queue hold; in a thread, so that a sender left waiting fails the test, not hangs it
    sender = threading.Thread(target=lambda: [wire.send({"n": n, "text": "x" * 1000}) for n in range(1000)],
                              daemon=True)
    try:
        sender.start()
        sender.join(3)
        assert not sender.is_alive() and wire.stopped.is_set()
    finally:
        wire.done.set()
        wire.thread.join(2)
        os.close(read_end)
        sys.stdout.close()


@pytest.mark.parametrize("event", ["retry", "transport_fallback"])
def test_retry_notice_separates_repeated_partial_text_without_echoing_errors(tmp_path, event):
    from types import SimpleNamespace
    from freehand.acp import Conversation
    messages = []
    ctl = SimpleNamespace(dir=tmp_path, listeners=[])
    conv = Conversation(ctl, None, messages.append)
    conv.active = True
    conv.event({"type": "text", "delta": "partial"})
    conv.event({"type": event, "error": "private-provider-credential", "message": "private-provider-credential"})
    conv.event({"type": "text", "delta": "replacement"})
    text = "".join(m["params"]["update"]["content"]["text"] for m in messages)
    assert "retry" in text.lower() and "private-provider-credential" not in text
    assert text.startswith("partial") and text.endswith("replacement")


def _write_raw_session(sid: str, cwd, *, title: str | None = None, mtime: float | None = None,
                       with_config: bool = True, with_session: bool = True) -> None:
    d = session.sessions_dir() / sid
    d.mkdir(parents=True, exist_ok=True)
    if with_config:
        (d / "config.json").write_text(json.dumps({"workdir": str(cwd)}) + "\n", encoding="utf-8")
    if with_session:
        info = {"id": sid, "cwd": str(cwd), "created": "2026-12-10T00:00:00+0000", "interactive": True}
        if title is not None:
            info["title"] = title
        (d / "session.json").write_text(json.dumps(info) + "\n", encoding="utf-8")
        if mtime is not None:
            os.utime(d / "session.json", (mtime, mtime))


def test_session_list_capability_filters_and_paging(peers, tmp_path):
    from datetime import datetime
    from freehand import acp
    a, b, link = tmp_path / "alpha", tmp_path / "beta", tmp_path / "alpha-link"
    a.mkdir()
    b.mkdir()
    link.symlink_to(a)

    peer = peers()
    assert peer.response(peer.send("session/list"))["error"]["code"] == -32600
    hello = peer.initialize()
    assert hello["agentCapabilities"].get("sessionCapabilities") == {"list": {}}
    assert peer.request("session/list") == {"sessions": []}

    # Sessions with no prompt yet must appear; incomplete directories, files, and symlinks must not.
    sid_a = peer.new(a)
    sid_b = peer.new(b)
    session.set_title(session.sessions_dir() / sid_b, "Named session")
    _write_raw_session("only-session", a, with_config=False)
    _write_raw_session("only-config", a, with_session=False)
    (session.sessions_dir() / "stray-file").write_text("x", encoding="utf-8")
    (session.sessions_dir() / "symlinked-session").symlink_to(session.sessions_dir() / sid_a)
    bad = session.sessions_dir() / "corrupt-json"
    bad.mkdir()
    (bad / "config.json").write_text("{}\n", encoding="utf-8")
    (bad / "session.json").write_text("{not-json", encoding="utf-8")

    listed = peer.request("session/list")
    assert "nextCursor" not in listed
    by_id = {entry["sessionId"]: entry for entry in listed["sessions"]}
    assert set(by_id) == {sid_a, sid_b}
    assert by_id[sid_a]["cwd"] == str(a.resolve()) and by_id[sid_a]["title"] is None
    assert by_id[sid_b]["cwd"] == str(b.resolve()) and by_id[sid_b]["title"] == "Named session"
    for entry in by_id.values():
        assert set(entry) == {"sessionId", "cwd", "title", "updatedAt"}
        assert entry["updatedAt"].endswith("Z")
        datetime.fromisoformat(entry["updatedAt"].replace("Z", "+00:00"))

    # cwd filter matches resolved paths, accepts null, and rejects relative or non-string paths.
    assert [e["sessionId"] for e in peer.request("session/list", {"cwd": str(link)})["sessions"]] == [sid_a]
    assert len(peer.request("session/list", {"cwd": None})["sessions"]) == 2
    assert peer.request("session/list", {"cwd": str(tmp_path / "missing")}) == {"sessions": []}
    for bad_cwd in (".", "relative/dir", "", 123):
        assert peer.response(peer.send("session/list", {"cwd": bad_cwd}))["error"]["code"] == -32602

    # Paging over more than one page (page size is acp.LIST_PAGE_SIZE = 100) returns every session once.
    assert acp.LIST_PAGE_SIZE == 100
    extra = acp.LIST_PAGE_SIZE + 5
    base_ts = 1_700_000_000
    for idx in range(extra):
        _write_raw_session(f"page-{idx:03d}", a.resolve(), mtime=base_ts + idx)
    seen, cursor, pages = [], None, 0
    while True:
        params = {"cwd": str(a)}
        if cursor is not None:
            params["cursor"] = cursor
        page = peer.request("session/list", params)
        pages += 1
        assert len(page["sessions"]) <= acp.LIST_PAGE_SIZE
        seen.extend(e["sessionId"] for e in page["sessions"])
        cursor = page.get("nextCursor")
        if cursor is None:
            break
    assert pages == 2
    assert len(seen) == extra + 1 and len(set(seen)) == extra + 1


def test_session_list_stability_vanishing_and_no_secret_reads(tmp_path, monkeypatch):
    import io
    from freehand import acp
    monkeypatch.setattr(acp, "LIST_PAGE_SIZE", 2)
    work = tmp_path / "work"
    other = tmp_path / "other"
    work.mkdir()
    other.mkdir()
    base_ts = 1_700_000_000
    for idx, name in enumerate(("s1", "s2", "s3", "s4")):
        _write_raw_session(name, work.resolve(), mtime=base_ts + idx * 10)
    # Tie-break test: two sessions with identical mtime stay deterministically ordered.
    _write_raw_session("s0a", work.resolve(), mtime=base_ts - 10)
    _write_raw_session("s0b", work.resolve(), mtime=base_ts - 10)
    _write_raw_session("other-1", other.resolve(), mtime=base_ts + 100)

    # Plant secret sentinels in transcripts, messages, config.json, and auth.json.
    s4_dir = session.sessions_dir() / "s4"
    (s4_dir / "transcript.json").write_text(json.dumps({"items": [{"role": "user", "content": "SECRET_TRANSCRIPT"}]}))
    (s4_dir / "messages.json").write_text(json.dumps([{"text": "SECRET_MESSAGE", "time": base_ts + 40}]))
    (s4_dir / "config.json").write_text(json.dumps({"workdir": str(work.resolve()), "note": "SECRET_CONFIG"}))
    (session.sessions_dir().parent / "auth.json").write_text(json.dumps({"token": "SECRET_AUTH"}))

    real_open, real_io_open = open, io.open
    forbidden = {"transcript.json", "messages.json", "config.json", "auth.json"}
    guard = [False]

    def guarded_open(file, *args, **kwargs):
        if guard[0] and os.path.basename(os.fspath(file)) in forbidden:
            raise AssertionError(f"session/list must not read {file}")
        return real_open(file, *args, **kwargs)

    def guarded_io_open(file, *args, **kwargs):
        if guard[0] and os.path.basename(os.fspath(file)) in forbidden:
            raise AssertionError(f"session/list must not read {file}")
        return real_io_open(file, *args, **kwargs)

    out = []
    server = acp.Server(out.append)

    def ask(rid, method, params=None):
        server.receive(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}).encode())
        return out[-1]

    def fail_transcript(_):
        raise AssertionError("session/list must not read transcript")

    try:
        ask(1, "initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        monkeypatch.setattr("builtins.open", guarded_open)
        monkeypatch.setattr(io, "open", guarded_io_open)
        monkeypatch.setattr(session, "first_user_text", fail_transcript)
        guard[0] = True
        with pytest.raises(AssertionError):
            (s4_dir / "config.json").read_text(encoding="utf-8")

        # Entry vanishing after scan read is skipped during page assembly and replaced from remaining rows.
        real_live = acp._live_session
        monkeypatch.setattr(acp, "_live_session", lambda d: d.name != "s3" and real_live(d))
        p1 = ask(2, "session/list", {"cwd": str(work)})["result"]
        assert [e["sessionId"] for e in p1["sessions"]] == ["s4", "s2"]
        c1 = p1["nextCursor"]
        assert isinstance(c1, str) and c1
        monkeypatch.setattr(acp, "_live_session", real_live)

        # Cursor bound to another cwd or malformed cursors must fail with -32602.
        assert ask(3, "session/list", {"cwd": str(other), "cursor": c1})["error"]["code"] == -32602
        for bad_cursor in ("", "not-valid-base64!", "e30=", 123):
            assert ask(4, "session/list", {"cursor": bad_cursor})["error"]["code"] == -32602

        # Mutate between pages: add a newer session and make a mid-list session vanish while listing.
        guard[0] = False
        _write_raw_session("s5-new", work.resolve(), mtime=base_ts + 200)
        guard[0] = True

        real_lstat = os.lstat
        vanished = str(session.sessions_dir() / "s0b" / "session.json")

        def vanish_once(path, *args, **kwargs):
            if os.fspath(path) == vanished:
                raise FileNotFoundError(vanished)
            return real_lstat(path, *args, **kwargs)

        monkeypatch.setattr(os, "lstat", vanish_once)
        p2 = ask(5, "session/list", {"cwd": str(work), "cursor": c1})["result"]
        assert [e["sessionId"] for e in p2["sessions"]] == ["s1", "s0a"]
        assert "nextCursor" not in p2

        # Exact multiple of page size omits nextCursor on the last page.
        guard[0] = False
        _write_raw_session("other-2", other.resolve(), mtime=base_ts + 90)
        guard[0] = True
        exact = ask(6, "session/list", {"cwd": str(other)})["result"]
        assert [e["sessionId"] for e in exact["sessions"]] == ["other-1", "other-2"]
        assert "nextCursor" not in exact

        # Long Unicode cwd keeps cursor compact via hashed cwd binding.
        guard[0] = False
        long_dir = tmp_path / ("ü" * 40) / ("ü" * 40) / ("ü" * 40)
        long_dir.mkdir(parents=True)
        for idx in range(3):
            _write_raw_session(f"u-{idx}", long_dir.resolve(), mtime=base_ts + idx)
        guard[0] = True
        lp1 = ask(7, "session/list", {"cwd": str(long_dir)})["result"]
        assert len(lp1["nextCursor"]) < 256
        lp2 = ask(8, "session/list", {"cwd": str(long_dir), "cursor": lp1["nextCursor"]})["result"]
        assert [e["sessionId"] for e in lp1["sessions"] + lp2["sessions"]] == ["u-2", "u-1", "u-0"]

        raw_out = json.dumps(out)
        for secret in ("SECRET_TRANSCRIPT", "SECRET_MESSAGE", "SECRET_CONFIG", "SECRET_AUTH"):
            assert secret not in raw_out
    finally:
        guard[0] = False
        server.close()


def _expected_default_instructions(sid: str) -> bytes:
    from freehand.runtime import progress, providers
    base = session.PROMPT.read_text(encoding="utf-8") + session.INTERACTIVE_NOTE
    rendered = (base.replace("{transcript_path}", str(session.sessions_dir() / sid / "transcript.json"))
                .replace("{image_part}", providers.get("openai-responses").image_part))
    return (rendered + progress.PROMPT).encode("utf-8")


def test_system_prompt_bytes_unchanged_without_meta(peers, tmp_path):
    srv = FakeResponses([[say("ok")], [say("ok")], [say("ok")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid_plain = peer.new(tmp_path)
        assert peer.response(peer.prompt(sid_plain, "hi"))["result"] == {"stopReason": "end_turn"}
        assert srv.requests[0]["instructions"].encode("utf-8") == _expected_default_instructions(sid_plain)
        assert (session.sessions_dir() / sid_plain / "prompt.md").read_bytes() == (
            session.PROMPT.read_text(encoding="utf-8") + session.INTERACTIVE_NOTE).encode("utf-8")

        sid_other = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": [],
                                                 "_meta": {"otherClient": {"k": 1}}})["sessionId"]
        assert peer.response(peer.prompt(sid_other, "hi"))["result"] == {"stopReason": "end_turn"}
        assert srv.requests[1]["instructions"].encode("utf-8") == _expected_default_instructions(sid_other)

        sid_empty = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": [],
                                                 "_meta": {"freehand": {"systemPrompt": {"append": ""}}}})["sessionId"]
        assert peer.response(peer.prompt(sid_empty, "hi"))["result"] == {"stopReason": "end_turn"}
        assert srv.requests[2]["instructions"].encode("utf-8") == _expected_default_instructions(sid_empty)
    finally:
        srv.close()


def test_system_prompt_append_once_and_protects_placeholders(peers, tmp_path):
    from freehand.runtime import providers
    extra = "Host policy: keep {transcript_path} and {image_part} literal."
    meta = {"freehand": {"systemPrompt": {"append": extra}}}
    srv = FakeResponses([[say("one")], [say("two")], [say("three")], [say("four")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": [], "_meta": meta})["sessionId"]
        assert peer.response(peer.prompt(sid, "first"))["result"] == {"stopReason": "end_turn"}
        first = srv.requests[0]["instructions"]
        prefix = _expected_default_instructions(sid).decode("utf-8")
        assert first.startswith(prefix) and first.endswith(extra)
        assert first.count(extra) == 1
        assert str(session.sessions_dir() / sid / "transcript.json") in first[:len(prefix)]
        assert providers.get("openai-responses").image_part in first[:len(prefix)]
        assert first.count("{transcript_path}") == 1 and first.count("{image_part}") == 1
        peer.close()

        resumed = peers()
        resumed.initialize()
        resumed.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert resumed.response(resumed.prompt(sid, "second"))["result"] == {"stopReason": "end_turn"}
        assert srv.requests[1]["instructions"] == first

        resumed.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": [], "_meta": meta})
        assert resumed.response(resumed.prompt(sid, "third"))["result"] == {"stopReason": "end_turn"}
        assert srv.requests[2]["instructions"] == first

        other_meta = {"freehand": {"systemPrompt": {"append": "Do not append a second time."}}}
        resumed.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": [], "_meta": other_meta})
        assert resumed.response(resumed.prompt(sid, "fourth"))["result"] == {"stopReason": "end_turn"}
        assert srv.requests[3]["instructions"] == first
    finally:
        srv.close()


def test_system_prompt_append_on_session_load_applies_once(peers, tmp_path):
    extra = "Loaded rule with {transcript_path} and {image_part}."
    meta = {"freehand": {"systemPrompt": {"append": extra}}}
    other_meta = {"freehand": {"systemPrompt": {"append": "Replacement must be ignored."}}}
    srv = FakeResponses([[say("one")], [say("two")], [say("three")], [say("four")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        assert peer.response(peer.prompt(sid, "first"))["result"] == {"stopReason": "end_turn"}
        assert extra not in srv.requests[0]["instructions"]
        peer.close()

        resumed = peers()
        resumed.initialize()
        resumed.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": [], "_meta": meta})
        assert resumed.response(resumed.prompt(sid, "second"))["result"] == {"stopReason": "end_turn"}
        loaded = srv.requests[1]["instructions"]
        assert loaded.endswith(extra) and loaded.count(extra) == 1
        assert loaded.count("{transcript_path}") == 1 and loaded.count("{image_part}") == 1
        resumed.close()

        reloaded = peers()
        reloaded.initialize()
        reloaded.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert reloaded.response(reloaded.prompt(sid, "third"))["result"] == {"stopReason": "end_turn"}
        assert srv.requests[2]["instructions"] == loaded

        reloaded.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": [],
                                          "_meta": other_meta})
        assert reloaded.response(reloaded.prompt(sid, "fourth"))["result"] == {"stopReason": "end_turn"}
        assert srv.requests[3]["instructions"] == loaded
    finally:
        srv.close()


def test_system_prompt_append_validation_and_size_limit(peers, tmp_path):
    exact_ascii = "a" * (32 * 1024)
    exact_utf8 = "é" * (16 * 1024)
    srv = FakeResponses([[say("ok")], [say("ok")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.request("session/new", {
            "cwd": str(tmp_path), "mcpServers": [],
            "_meta": {"freehand": {"systemPrompt": {"append": exact_ascii}}},
        })["sessionId"]
        assert peer.response(peer.prompt(sid, "exact"))["result"] == {"stopReason": "end_turn"}
        assert srv.requests[0]["instructions"].endswith(exact_ascii)

        sid_u = peer.request("session/new", {
            "cwd": str(tmp_path), "mcpServers": [],
            "_meta": {"freehand": {"systemPrompt": {"append": exact_utf8}}},
        })["sessionId"]
        assert peer.response(peer.prompt(sid_u, "utf8"))["result"] == {"stopReason": "end_turn"}
        assert srv.requests[1]["instructions"].endswith(exact_utf8)

        before_dirs = set(session.sessions_dir().iterdir())
        for bad_meta in (
            "not-an-object",
            {"freehand": None},
            {"freehand": "not-an-object"},
            {"freehand": {"systemPrompt": None}},
            {"freehand": {"systemPrompt": "not-an-object"}},
            {"freehand": {"systemPrompt": {"append": None}}},
            {"freehand": {"systemPrompt": {"append": 123}}},
            {"freehand": {"systemPrompt": {"append": "has\x00nul"}}},
            {"freehand": {"systemPrompt": {"append": "a" * (32 * 1024 + 1)}}},
            {"freehand": {"systemPrompt": {"append": "é" * (16 * 1024) + "a"}}},
        ):
            err = peer.response(peer.send("session/new", {"cwd": str(tmp_path), "mcpServers": [], "_meta": bad_meta}))
            assert err["error"]["code"] == -32602
        assert set(session.sessions_dir().iterdir()) == before_dirs

        too_big = {"freehand": {"systemPrompt": {"append": "a" * (32 * 1024 + 1)}}}
        err = peer.response(peer.send("session/load", {"sessionId": sid, "cwd": str(tmp_path),
                                                       "mcpServers": [], "_meta": too_big}))
        assert err["error"]["code"] == -32602 and "32 KiB" in err["error"]["message"]
    finally:
        srv.close()


def test_system_prompt_append_does_not_leak_into_auto_title(peers, tmp_path):
    extra = "Reply only in JSON."
    srv = FakeResponses([[say("ok")], [say("Short title")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.request("session/new", {
            "cwd": str(tmp_path), "mcpServers": [],
            "_meta": {"freehand": {"systemPrompt": {"append": extra}}},
        })["sessionId"]
        assert peer.response(peer.prompt(sid, "hello"))["result"] == {"stopReason": "end_turn"}
        assert srv.requests[0]["instructions"].endswith(extra)
        peer.close()

        assert session.auto_title(session.sessions_dir() / sid) == "Short title"
        assert srv.requests[1]["instructions"] == session.TITLE_PROMPT
    finally:
        srv.close()


STEER_META = {"freehand": {"steer": True}}
STEER_OK = {"stopReason": "end_turn", "_meta": {"freehand": {"steerAccepted": True}}}


@contextlib.contextmanager
def held_srv(text, *more):
    entered, release = threading.Event(), threading.Event()
    srv = FakeResponses([lambda _: (entered.set(), release.wait(5), [say(text)])[2], *more])
    configure(srv)
    try:
        yield srv, entered, release
    finally:
        release.set()
        srv.close()


def test_prompt_rejects_overlap_without_steer_meta(peers, tmp_path):
    with held_srv("first") as (srv, entered, release):
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "initial")
        assert entered.wait(3)
        assert peer.response(peer.prompt(sid, "plain overlap"))["error"]["code"] == -32000
        assert peer.response(peer.prompt(sid, "no", _meta={"freehand": {"steer": False}}))["error"]["code"] == -32000
        for bad in (None, {"freehand": "yes"}, {"freehand": {"steer": "yes"}}):
            assert peer.response(peer.prompt(sid, "bad flag", _meta=bad))["error"]["code"] == -32602
        release.set()
        assert peer.response(rid)["result"] == {"stopReason": "end_turn"} and len(srv.requests) == 1


def test_prompt_accepts_two_steers_in_same_turn(peers, tmp_path):
    with held_srv("first", [say("after steers")]) as (srv, entered, release):
        peer = peers()
        assert peer.initialize().get("_meta", {}).get("freehand", {}).get("steer") is True
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "initial")
        assert entered.wait(3)
        s1, s2 = peer.prompt(sid, "steer one", _meta=STEER_META), peer.prompt(sid, "steer two", _meta=STEER_META)
        assert peer.response(s1)["result"] == STEER_OK and peer.response(s2)["result"] == STEER_OK
        assert peer.response(peer.prompt(sid, "steer three", _meta=STEER_META))["error"]["code"] == -32000
        release.set()
        assert peer.response(rid)["result"] == {"stopReason": "end_turn"} and len(srv.requests) == 2
        users = [i["content"][0]["text"] for i in srv.requests[1]["input"] if i.get("role") == "user"]
        assert users[-2:] == ["steer one", "steer two"]
        assert len(json.loads((session.sessions_dir() / sid / "messages.json").read_text())) == 1


def test_prompt_rejects_late_steer_without_starting_turn(tmp_path):
    from freehand import acp
    srv = FakeResponses([[say("done")]])
    configure(srv)
    inbox, replies, closing, release = queue.Queue(), {}, threading.Event(), threading.Event()
    server = acp.Server(inbox.put)

    def wait_for(rid):
        while rid not in replies:
            msg = inbox.get(timeout=10)
            if "id" in msg:
                replies[msg["id"]] = msg
        return replies.pop(rid)

    def ask(rid, method, params, wait=True):
        server.receive(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}).encode())
        return wait_for(rid) if wait else None

    try:
        ask(1, "initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = ask(2, "session/new", {"cwd": str(tmp_path), "mcpServers": []})["result"]["sessionId"]
        ctl = server.sessions[sid].ctl
        orig = ctl.agent.run_turn
        ctl.agent.run_turn = lambda *a, **kw: (orig(*a, **kw), closing.set(), release.wait())[0]
        ask(3, "session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "go"}]}, False)
        assert closing.wait(3)
        steer = {"sessionId": sid, "prompt": [{"type": "text", "text": "late"}], "_meta": STEER_META}
        assert ask(4, "session/prompt", steer)["error"]["code"] == -32000
        release.set()
        assert wait_for(3)["result"] == {"stopReason": "end_turn"}
        assert ask(5, "session/prompt", steer)["error"]["code"] == -32000
        assert len(srv.requests) == 1 and len(ctl.messages()) == 1
    finally:
        release.set()
        server.close()
        srv.close()


def test_prompt_rejects_steer_image(peers, tmp_path):
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    img = [{"type": "image", "mimeType": "image/png", "data": png}]
    srv = FakeResponses([[say("saw image")]])
    configure(srv)
    with contextlib.closing(srv):
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        for blocks in (img, [{"type": "text", "text": "   "}], [{"type": "text", "text": "\ud800"}],
                       [{"type": "resource_link", "uri": "file:///a.py", "name": "a"}]):
            rid = peer.send("session/prompt", {"sessionId": sid, "prompt": blocks, "_meta": STEER_META})
            assert peer.response(rid)["error"]["code"] == -32602
        peer.request("session/prompt", {"sessionId": sid, "prompt": img})
        parts = srv.requests[0]["input"][0]["content"]
        assert len(srv.requests) == 1 and any(p["type"] == "input_image" for p in parts)


def test_cancel_drops_accepted_steer(peers, tmp_path):
    with held_srv("late", [say("continued")]) as (srv, entered, release):
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "wait for model")
        assert entered.wait(3)
        assert peer.response(peer.prompt(sid, "drop me", _meta=STEER_META))["result"] == STEER_OK
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert peer.response(rid)["result"] == {"stopReason": "cancelled"}
        release.set()
        assert peer.response(peer.prompt(sid, "continue"))["result"] == {"stopReason": "end_turn"}
        assert "drop me" not in json.dumps(srv.requests[1]["input"])
        assert "drop me" not in (session.sessions_dir() / sid / "log" / "journal.jsonl").read_text()
