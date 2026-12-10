"""ACP v1 over newline-delimited JSON-RPC on stdio; no changes to the agent's tools or loop."""
from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import itertools
import json
import os
import queue
import re
import select
import signal
import stat
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from freehand import __version__, acp_mcp, control, mcp, session
from freehand.runtime.agent import image_part

MAX_BYTES = 16 * 1024 * 1024
LIST_PAGE_SIZE = 100
SESSION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
CURSOR_RE = re.compile(r"[A-Za-z0-9_-]+={0,2}")
MAX_SYSTEM_PROMPT_APPEND_BYTES = 32 * 1024


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        self.code, self.message = code, message


def string(obj: dict[str, Any], key: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value or "\x00" in value:
        raise RpcError(-32602, f"{key} must be a nonempty string.")
    return value


def _iso_utc(updated_ns: int) -> str | None:
    try:
        return datetime.fromtimestamp(updated_ns // 1_000_000_000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (OverflowError, OSError, ValueError):
        return None


def _encode_cursor(updated_ns: int, sid: str, cwd: str | None) -> str:
    raw = json.dumps({"v": 1, "t": updated_ns, "s": sid, "c": cwd}, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def _decode_cursor(token: Any, cwd: str | None) -> tuple[int, str]:
    if not isinstance(token, str) or not token or len(token) > 4096 or not CURSOR_RE.fullmatch(token):
        raise RpcError(-32602, "Invalid cursor.")
    try:
        data = json.loads(base64.urlsafe_b64decode(token.encode("ascii")).decode("utf-8"))
    except (ValueError, binascii.Error, UnicodeDecodeError):
        raise RpcError(-32602, "Invalid cursor.") from None
    if (not isinstance(data, dict) or set(data) != {"v", "t", "s", "c"}
            or type(data["v"]) is not int or data["v"] != 1 or type(data["t"]) is not int
            or not isinstance(data["s"], str) or not SESSION_ID.fullmatch(data["s"])
            or data["c"] != cwd):
        raise RpcError(-32602, "Invalid cursor.")
    return data["t"], data["s"]


def _live_session(d: Path) -> bool:
    try:
        return stat.S_ISREG(os.lstat(d / "session.json").st_mode) and stat.S_ISREG(os.lstat(d / "config.json").st_mode)
    except OSError:
        return False


def list_sessions(params: dict[str, Any]) -> dict[str, Any]:
    """List saved sessions from metadata files only; never read transcripts or config contents."""
    raw_cwd = params.get("cwd")
    filter_cwd: str | None = None
    if raw_cwd is not None:
        if not isinstance(raw_cwd, str) or not raw_cwd or "\x00" in raw_cwd or not Path(raw_cwd).is_absolute():
            raise RpcError(-32602, "cwd must be an absolute path.")
        try:
            filter_cwd = str(Path(raw_cwd).resolve())
        except (OSError, RuntimeError):
            raise RpcError(-32602, "cwd must be an absolute path.") from None
    cwd_key = hashlib.sha256(filter_cwd.encode("utf-8")).hexdigest() if filter_cwd is not None else None
    raw_cursor = params.get("cursor")
    after = _decode_cursor(raw_cursor, cwd_key) if raw_cursor is not None else None
    root = session.sessions_dir()
    rows: list[tuple[int, str, str, str | None]] = []
    try:
        with os.scandir(root) as entries:
            for entry in entries:
                sid = entry.name
                if not SESSION_ID.fullmatch(sid):
                    continue
                try:
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                    d = Path(entry.path)
                    sfile = d / "session.json"
                    sstat = os.lstat(sfile)
                    cstat = os.lstat(d / "config.json")
                    if (not stat.S_ISREG(sstat.st_mode) or not stat.S_ISREG(cstat.st_mode)
                            or sstat.st_size > 1_048_576):
                        continue
                    data = json.loads(sfile.read_text(encoding="utf-8"))
                except (OSError, ValueError, UnicodeDecodeError):
                    continue
                if not isinstance(data, dict):
                    continue
                entry_cwd = data.get("cwd")
                if (not isinstance(entry_cwd, str) or not entry_cwd or "\x00" in entry_cwd
                        or not Path(entry_cwd).is_absolute()):
                    continue
                if filter_cwd is not None:
                    try:
                        if str(Path(entry_cwd).resolve()) != filter_cwd:
                            continue
                    except (OSError, RuntimeError):
                        continue
                updated_ns = sstat.st_mtime_ns
                try:
                    mstat = os.lstat(d / ".state" / "meta.json")
                    if stat.S_ISREG(mstat.st_mode):
                        updated_ns = max(updated_ns, mstat.st_mtime_ns)
                except OSError:
                    pass
                if after is not None and (updated_ns, sid) >= after:
                    continue
                raw_title = data.get("title")
                title = raw_title if isinstance(raw_title, str) and raw_title else None
                rows.append((updated_ns, sid, entry_cwd, title))
    except OSError:
        return {"sessions": []}
    rows.sort(key=lambda r: (r[0], r[1]), reverse=True)
    live = list(itertools.islice((r for r in rows if _live_session(root / r[1])), LIST_PAGE_SIZE + 1))
    page = live[:LIST_PAGE_SIZE]
    result: dict[str, Any] = {
        "sessions": [
            {"sessionId": sid, "cwd": cwd, "title": title, "updatedAt": _iso_utc(updated_ns)}
            for updated_ns, sid, cwd, title in page
        ]
    }
    if len(live) > LIST_PAGE_SIZE:
        result["nextCursor"] = _encode_cursor(page[-1][0], page[-1][1], cwd_key)
    return result


def system_prompt_append(meta: Any) -> str | None:
    if meta is None:
        return None
    if not isinstance(meta, dict):
        raise RpcError(-32602, "_meta must be an object.")
    if "freehand" not in meta:
        return None
    freehand = meta["freehand"]
    if not isinstance(freehand, dict):
        raise RpcError(-32602, "_meta.freehand must be an object.")
    if "systemPrompt" not in freehand:
        return None
    prompt = freehand["systemPrompt"]
    if not isinstance(prompt, dict):
        raise RpcError(-32602, "_meta.freehand.systemPrompt must be an object.")
    if "append" not in prompt:
        return None
    append = prompt["append"]
    if not isinstance(append, str) or "\x00" in append:
        raise RpcError(-32602, "_meta.freehand.systemPrompt.append must be a string without NUL bytes.")
    try:
        size = len(append.encode("utf-8"))
    except UnicodeEncodeError:
        raise RpcError(-32602, "_meta.freehand.systemPrompt.append must be valid UTF-8.") from None
    if size > MAX_SYSTEM_PROMPT_APPEND_BYTES:
        raise RpcError(-32602, "_meta.freehand.systemPrompt.append exceeds 32 KiB.")
    return append or None


def steer_flag(params: dict[str, Any]) -> bool:
    meta = params.get("_meta", {})
    if not isinstance(meta, dict):
        raise RpcError(-32602, "_meta must be an object.")
    freehand = meta.get("freehand", {})
    if not isinstance(freehand, dict):
        raise RpcError(-32602, "_meta.freehand must be an object.")
    flag = freehand.get("steer", False)
    if type(flag) is not bool:
        raise RpcError(-32602, "_meta.freehand.steer must be a boolean.")
    return flag


def content(blocks: Any, *, text_only: bool = False) -> tuple[str, list[tuple[str, bytes]]]:
    if not isinstance(blocks, list) or not blocks:
        raise RpcError(-32602, "prompt must be a nonempty list of content blocks.")
    texts, images = [], []
    for block in blocks:
        if not isinstance(block, dict):
            raise RpcError(-32602, "Content blocks must be objects.")
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise RpcError(-32602, "Text content must be a string.")
            texts.append(text)
        elif text_only:
            raise RpcError(-32602, "Steering prompts support text content only.")
        elif kind == "resource_link":
            texts.append(f"{string(block, 'name')}: {string(block, 'uri')}")
        elif kind in ("image", "resource"):
            resource = block if kind == "image" else block.get("resource")
            if not isinstance(resource, dict):
                raise RpcError(-32602, "resource must be an object.")
            label = "image" if kind == "image" else string(resource, "uri")
            if kind == "resource" and isinstance(resource.get("text"), str):
                texts.append(f"{label}:\n{resource['text']}")
                continue
            try:
                data = base64.b64decode(string(resource, "data" if kind == "image" else "blob"), validate=True)
            except (ValueError, binascii.Error):
                raise RpcError(-32602, "Invalid base64 content.") from None
            mime = resource.get("mimeType", "")
            if isinstance(mime, str) and mime.startswith("image/"):
                part = image_part(data)
                if not part or not part["image_url"].startswith(f"data:{mime};"):
                    raise RpcError(-32602, "Unsupported image format or mismatched MIME type.")
                images.append((label, data))
            elif kind == "resource":
                try:
                    texts.append(f"{label}:\n{data.decode('utf-8')}")
                except UnicodeDecodeError:
                    raise RpcError(-32602, "Binary resources other than images are not supported.") from None
            else:
                raise RpcError(-32602, "Image content requires a supported image MIME type.")
        else:
            raise RpcError(-32602, "Unsupported prompt content type.")
    text = "\n\n".join(texts)
    if len(images) > control.IMAGES_MAX or not (text.strip() or images):
        raise RpcError(-32602, "The prompt is empty or contains too many images (maximum 8).")
    return text, images


class Conversation:
    def __init__(self, ctl: control.Controller, broker: acp_mcp.Broker, write: Callable[[dict], None]):
        self.ctl, self.broker, self.write = ctl, broker, write
        self.lock = threading.RLock()
        self.active = False
        self.cancelled = False
        self.cancel_done = threading.Event()
        self.cancel_done.set()
        self.status = "error"
        self.not_sent = False               # the turn ended before the prompt was recorded
        self.tool: str | None = None
        self.output = ""
        self.finished: threading.Thread | None = None
        ctl.listeners.append(self.event)

    def update(self, **update: Any) -> None:
        self.write({"jsonrpc": "2.0", "method": "session/update",
                    "params": {"sessionId": self.ctl.dir.name, "update": update}})

    def text(self, kind: str, text: str) -> None:
        if text:
            self.update(sessionUpdate=kind, content={"type": "text", "text": text})

    def start_tool(self, event: dict[str, Any]) -> None:
        self.tool = uuid.uuid4().hex
        self.output = ""
        args = event.get("args") or {}
        name = event.get("name", "tool")
        self.update(sessionUpdate="tool_call", toolCallId=self.tool, title=str(args.get("description") or name),
                    kind="execute" if name == "bash" else "other", status="in_progress", rawInput=args)

    def tool_update(self, text: str, status: str) -> None:
        if self.tool:
            self.update(sessionUpdate="tool_call_update", toolCallId=self.tool, status=status,
                        content=[{"type": "content", "content": {"type": "text", "text": text}}])

    def event(self, event: dict[str, Any]) -> None:
        with self.lock:
            if not self.active:
                return
            kind = event["type"]
            if kind in ("text", "reasoning"):
                self.text("agent_message_chunk" if kind == "text" else "agent_thought_chunk", event.get("delta", ""))
            elif kind in ("retry", "transport_fallback"):
                # ACP chunks cannot be retracted; separate a restarted response from its partial predecessor.
                self.text("agent_message_chunk", "\n\n[Retrying the model request; partial output may repeat.]\n\n")
            elif kind == "tool_start":
                self.start_tool(event)
            elif kind == "tool_output" and self.tool:
                self.output = (self.output + event.get("delta", ""))[:control.OUTPUT_MAX]
                self.tool_update(self.output, "in_progress")
            elif kind == "tool_end":
                self.tool_update(event.get("output", ""), "completed" if event.get("ok") else "failed")
                self.tool = None
            elif kind == "turn_end":
                self.status = event["status"]
                # only a session another process took first ends in an error with the message handed back
                self.not_sent = self.status == "error" and bool(event.get("not_sent"))
                if self.status not in ("replied", "interrupted", "error"):
                    self.text("agent_message_chunk", event.get("summary", ""))

    def prompt(self, rid: Any, blocks: Any, finish: Callable[[Any, dict], None], *, steer: bool = False) -> None:
        text, images = content(blocks, text_only=steer)
        if steer:
            try:
                text.encode("utf-8")
            except UnicodeEncodeError:
                raise RpcError(-32602, "Steering text must be valid UTF-8.") from None
            with self.lock:
                if not self.active or self.cancelled or self.ctl.closed:
                    raise RpcError(-32000, "No active prompt can accept steering in this session.")
                if not self.ctl.agent.admit_steer(text.strip()):
                    raise RpcError(-32000, "Steering is unavailable or the steering queue is full.")
                finish(rid, {"result": {"stopReason": "end_turn", "_meta": {"freehand": {"steerAccepted": True}}}})
                return
        with self.lock:
            if self.active:
                raise RpcError(-32000, "A prompt is already running in this session.")
            if session.credentials_problem(self.ctl.agent.cfg):
                raise RpcError(-32000, "Authentication required. Run `freehand login` in a terminal first.")
            self.active, self.cancelled, self.status, self.not_sent = True, False, "error", False
        try:
            self.ctl.send(text, images)
        except Exception:
            self.active = False
            raise

        def wait() -> None:
            self.ctl.worker.join()
            while True:
                self.cancel_done.wait()
                with self.lock:
                    if not self.cancel_done.is_set():
                        continue
                    if self.tool:
                        self.tool_update(self.output, "failed")
                        self.tool = None
                    reasons = {"replied": "end_turn", "done": "end_turn", "stopped_refusal": "refusal",
                               "stopped_max_turns": "max_turn_requests", "context_full": "max_tokens"}
                    if self.not_sent:
                        # -32000 as for the busy check in prompt(): nothing was recorded, so the client may resend
                        reply = {"error": {"code": -32000, "message": "Session is running in another Freehand "
                                                                      "process; the prompt was not sent."}}
                    elif self.cancelled or self.status == "interrupted":
                        reply = {"result": {"stopReason": "cancelled"}}
                    elif self.status in reasons:
                        reply = {"result": {"stopReason": reasons[self.status]}}
                    else:
                        reply = {"error": {"code": -32603,
                                           "message": "The Freehand turn failed or reached a usage limit."}}
                    self.active = False
                    finish(rid, reply)
                    return

        self.finished = threading.Thread(target=wait, name="freehand-acp-prompt", daemon=True)
        self.finished.start()

    def cancel(self) -> None:
        with self.lock:
            if not self.active:
                return
            self.cancelled = True
            self.cancel_done.clear()
        try:
            self.ctl.interrupt()
            self.broker.cancel()
        finally:
            self.cancel_done.set()

    def replay(self) -> None:
        for event in control.history(self.ctl.dir):
            kind = event["type"]
            if kind in ("user", "assistant", "thought"):
                self.text({"user": "user_message_chunk", "assistant": "agent_message_chunk",
                           "thought": "agent_thought_chunk"}[kind], event.get("text", ""))
                for name in event.get("pictures", []):
                    data, mime = self.ctl.image_file(str(self.ctl.dir / "images" / name))
                    self.update(sessionUpdate="user_message_chunk", content={"type": "image", "mimeType": mime,
                                                                            "data": base64.b64encode(data).decode()})
            elif kind == "tool":
                self.start_tool(event)
                self.tool_update(event.get("output", ""), "completed" if event.get("ok") else "failed")
                self.tool = None

    def close(self) -> None:
        self.cancel()
        self.ctl.closed = True
        self.ctl.suggestions.cancel()
        if self.ctl.tail:
            self.ctl.tail.set()
        if self.finished:
            self.finished.join(10)
        self.broker.close()
        self.ctl.listeners.remove(self.event)


class Server:
    def __init__(self, write: Callable[[dict], None], overrides: dict[str, Any] | None = None):
        self.write, self.overrides = write, overrides or {}
        self.initialized = False
        self.sessions: dict[str, Conversation] = {}
        self.pending: set[Any] = set()
        self.lock = threading.Lock()

    def finish(self, rid: Any, reply: dict[str, Any]) -> None:
        with self.lock:
            self.write({"jsonrpc": "2.0", "id": rid, **reply})
            self.pending.discard(rid)

    def receive(self, raw: bytes) -> None:
        try:
            msg = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self.write({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
            return
        if (not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str)
                or ("id" in msg and type(msg["id"]) not in (int, str, type(None)))):
            self.write({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}})
            return
        method, rid = msg["method"], msg.get("id")
        notification = "id" not in msg
        if notification and method != "session/cancel":
            return
        if not notification:
            with self.lock:
                if rid in self.pending:
                    # Do not send a second response bearing the id of the still-running request.
                    self.write({"jsonrpc": "2.0", "id": None,
                                "error": {"code": -32600, "message": "Duplicate outstanding request id"}})
                    return
                self.pending.add(rid)
        try:
            params = msg.get("params", {})
            if not isinstance(params, dict):
                raise RpcError(-32602, "params must be an object.")
            result = self.dispatch(method, params, rid)
            if method == "session/prompt":
                return
            reply = {"result": result}
        except RpcError as exc:
            reply = {"error": {"code": exc.code, "message": exc.message}}
        except ValueError:
            reply = {"error": {"code": -32602, "message": "Invalid session or MCP configuration."}}
        except control.ControlError:
            reply = {"error": {"code": -32000, "message": "Session is busy or unavailable."}}
        except Exception:
            # Client MCP values and provider errors may carry secrets. Protocol diagnostics must not echo them.
            reply = {"error": {"code": -32603, "message": "Freehand could not complete the request."}}
        if not notification:
            self.finish(rid, reply)

    def dispatch(self, method: str, params: dict[str, Any], rid: Any) -> dict[str, Any]:
        if method == "initialize":
            if self.initialized:
                raise RpcError(-32600, "Already initialized.")
            if type(params.get("protocolVersion")) is not int or params["protocolVersion"] < 1:
                raise RpcError(-32602, "protocolVersion must be a positive integer.")
            if not isinstance(params.get("clientCapabilities", {}), dict):
                raise RpcError(-32602, "clientCapabilities must be an object.")
            self.initialized = True
            return {"protocolVersion": 1, "agentInfo": {"name": "freehand", "version": __version__},
                    "agentCapabilities": {"loadSession": True,
                                          "promptCapabilities": {"image": True, "embeddedContext": True},
                                          "mcpCapabilities": {"http": True, "sse": False},
                                          "sessionCapabilities": {"list": {}}}, "authMethods": [],
                    "_meta": {"freehand": {"steer": True}}}
        if not self.initialized:
            raise RpcError(-32600, "Initialize the connection first.")
        if method == "session/list":
            return list_sessions(params)
        if method in ("session/new", "session/load"):
            return self.open(params, load=method == "session/load")
        if method not in ("session/prompt", "session/cancel"):
            raise RpcError(-32601, "Method not found")
        sid = string(params, "sessionId")
        conv = self.sessions.get(sid)
        if conv is None:
            raise RpcError(-32602, "Unknown sessionId; create or load the session first.")
        if method == "session/cancel":
            conv.cancel()
        else:
            conv.prompt(rid, params.get("prompt"), self.finish, steer=steer_flag(params))
        return {}

    def open(self, params: dict[str, Any], *, load: bool) -> dict[str, Any]:
        if len(self.sessions) >= 64 and (not load or params.get("sessionId") not in self.sessions):
            raise RpcError(-32001, "Too many open sessions; start another ACP connection.")
        cwd = Path(string(params, "cwd"))
        if not cwd.is_absolute() or not cwd.is_dir():
            raise RpcError(-32602, "cwd must be an existing absolute directory.")
        cwd = cwd.resolve()
        specs = acp_mcp.validate(params.get("mcpServers"), cwd)
        append = system_prompt_append(params.get("_meta"))
        if load:
            sid = string(params, "sessionId")
            if not SESSION_ID.fullmatch(sid):
                raise RpcError(-32602, "Invalid sessionId.")
            directory = session.sessions_dir() / sid
            if directory.is_symlink() or not (directory / "config.json").is_file():
                raise RpcError(-32602, "Session not found.")
            config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            if Path(config["workdir"]).resolve() != cwd:
                raise RpcError(-32602, "cwd does not match the saved session directory.")
            old = self.sessions.get(sid)
            if old:
                if old.active:
                    raise RpcError(-32000, "Cannot load a session while a prompt is running.")
                old.close()
                del self.sessions[sid]
        else:
            overrides = {**self.overrides, "system_prompt_append": append} if append else self.overrides
            directory = session.create(cwd, interactive=True, overrides=overrides)
        broker = acp_mcp.Broker(directory, specs)
        try:
            ctl = control.Controller(directory, cwd)
            if ctl.locked_elsewhere():
                ctl.closed = True
                raise RpcError(-32000, "Session is running in another Freehand process.")
            if load and append and not ctl.agent.cfg.get("system_prompt_append"):
                disk_cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
                if not disk_cfg.get("system_prompt_append"):
                    disk_cfg["system_prompt_append"] = append
                    session._atomic_write_json(directory / "config.json", disk_cfg)
                    ctl.agent.cfg["system_prompt_append"] = append
                    ctl.agent.load_prompt()
            known = acp_mcp.servers(session.load_settings(), directory)
            names = [name for name, spec in known.items() if not spec.get("_acp_removed")]
            ctl.mcp_names = names
            ctl.agent.strict_inbox = True
            if load and not ctl.fresh:
                ctl.mcp_refresh = ("<context>\nMCP connections have been refreshed for this session. "
                                   "The current server list replaces the earlier list.\n"
                                   + (mcp.note(names, session.own_command() + " mcp") if names else "No MCP servers.")
                                   + "\n</context>")
            conv = Conversation(ctl, broker, self.write)
            if load:
                conv.replay()
            self.sessions[directory.name] = conv
        except Exception:
            if "ctl" in locals():
                ctl.closed = True
                ctl.suggestions.cancel()
            broker.close()
            raise
        return {} if load else {"sessionId": directory.name}

    def close(self) -> None:
        for conv in self.sessions.values():
            conv.cancel()
        for conv in self.sessions.values():
            conv.close()


class Stdio:
    """Bounded output: memory stays bounded however slowly the client reads, and a client that stops reading holds up a
    sender (and with it a cancellation) for at most STALL_S, after which it counts as gone."""
    STALL_S = 5                      # how long the client may leave one message unread before it counts as gone

    def __init__(self):
        self.queue: queue.Queue[bytes] = queue.Queue(maxsize=128)
        self.stopped = threading.Event()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.write, name="freehand-acp-stdout", daemon=True)
        self.thread.start()

    def send(self, msg: dict[str, Any]) -> None:
        if self.stopped.is_set():
            return
        data = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")
        # A burst, such as the replay of a long session on session/load, outruns the writer even while the client
        # reads: wait for room. write() decides when the client has stopped reading, and sets stopped then.
        while not self.stopped.is_set():
            with contextlib.suppress(queue.Full):
                self.queue.put(data, timeout=.1)
                return

    def write(self) -> None:
        fd = sys.stdout.fileno()
        os.set_blocking(fd, False)
        try:
            while not self.stopped.is_set():
                try:
                    data = memoryview(self.queue.get(timeout=.1))
                except queue.Empty:
                    if self.done.is_set():
                        return
                    continue
                deadline = time.monotonic() + self.STALL_S
                while data and not self.stopped.is_set():
                    if time.monotonic() > deadline:
                        self.stopped.set()
                        break
                    if select.select([], [fd], [], .1)[1]:
                        try:
                            data = data[os.write(fd, data):]
                        except BlockingIOError:
                            continue
        except OSError:
            pass
        finally:
            self.stopped.set()                 # however the writer ends, no sender is left waiting for room


def run(overrides: dict[str, Any] | None = None) -> int:
    wire = Stdio()
    server = Server(wire.send, overrides)
    buffer = b""
    previous = signal.getsignal(signal.SIGTERM)

    def stop(*_: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        fd = sys.stdin.fileno()
        while not wire.stopped.is_set():
            if not select.select([fd], [], [], .1)[0]:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            buffer += chunk
            while b"\n" in buffer:
                raw, buffer = buffer.split(b"\n", 1)
                if len(raw) > MAX_BYTES:
                    raise RpcError(-32600, "ACP message exceeds 16 MiB.")
                server.receive(raw)
            if len(buffer) > MAX_BYTES:
                raise RpcError(-32600, "ACP message exceeds 16 MiB.")
    except RpcError as exc:
        wire.send({"jsonrpc": "2.0", "id": None, "error": {"code": exc.code, "message": exc.message}})
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        with contextlib.suppress(KeyboardInterrupt):
            server.close()
        wire.done.set()
        wire.thread.join(6)
        signal.signal(signal.SIGTERM, previous)
    return 0
