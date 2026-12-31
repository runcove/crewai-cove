"""A stand-in Cove server inside your own process, for tests and for trying the example offline.

It answers the API calls the tools make. A "VM" is a temporary folder, and commands are real
commands that run on YOUR machine, as you: this is no sandbox, so give it only commands you trust.
``/workspace`` and ``/tmp`` in a command mean folders inside that temporary folder.

    with StandInCove() as server, cove_tools(cove=server.client()) as tools:
        ...
"""

from __future__ import annotations

import codecs
import hashlib
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

import httpx
from cove_sdk import API_VERSION, CoveClient

_HEADERS = {"x-cove-api-version": str(API_VERSION)}
_GUEST_PATH = re.compile(r"(?<![\w./-])/(?=(?:workspace|tmp)(?![\w.-]))")


@dataclass
class Vm:
    name: str
    root: Path
    request: dict[str, Any]
    state: str = "creating"
    cut_next: bool = False
    """Lose the connection after the next command's first output."""
    no_wake: str = ""
    """Why Cove will not wake it when it is hibernated, in Cove's words."""
    sync_pending: int = 0
    """So many starts and wakes are refused because Cove still stores the disk."""


@dataclass
class Call:
    method: str
    path: str
    body: Any


@dataclass
class StandInCove:
    vms: dict[str, Vm] = field(default_factory=dict)
    deleted: list[str] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)
    new_vm_state: str = "running"
    wake_first: bool = False
    """Someone wakes the VM just before the next wake arrives, which Cove then refuses."""
    _faults: list[tuple[str, str, httpx.Response | None]] = field(default_factory=list)
    _clients: list[CoveClient] = field(default_factory=list)

    def client(self) -> CoveClient:
        client = CoveClient(
            "https://stand-in.invalid", token="none", transport=httpx.MockTransport(self._answer)
        )
        self._clients.append(client)
        return client

    def fail_next(self, method: str, ending: str, status: int, code: str, **headers: str) -> None:
        """Refuse the next ``method`` call whose path ends in ``ending``."""
        named = {name.replace("_", "-"): value for name, value in headers.items()}
        self._faults.append((method, ending, _error(status, code, named)))

    def deny_next(self, method: str, ending: str, reason: dict[str, Any]) -> None:
        """Refuse as Cove does for want of quota or room: numbers, and no message."""
        denied = httpx.Response(409, json=reason, headers=_HEADERS)
        self._faults.append((method, ending, denied))

    def go_silent(self, method: str, ending: str) -> None:
        """Never answer the next such call: a caller's time limit is over at once."""
        self._faults.append((method, ending, None))

    def execs(self) -> list[dict[str, Any]]:
        return [call.body for call in self.calls if call.path.endswith("/exec")]

    def add_vm(self, name: str, state: str = "running") -> Vm:
        root = self._dir / name
        for folder in ("root", "tmp"):
            (root / folder).mkdir(parents=True)
        self.vms[name] = Vm(name, root, {}, state)
        return self.vms[name]

    def __enter__(self) -> StandInCove:
        self._dir = Path(tempfile.mkdtemp(prefix="stand-in-cove-")).resolve()
        return self

    def __exit__(self, *_: object) -> None:
        for client in self._clients:
            client.close()
        shutil.rmtree(self._dir)

    # -- routes

    def _answer(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        is_json = request.headers.get("content-type", "").startswith("application/json")
        body: Any = json.loads(request.content) if is_json and request.content else None
        self.calls.append(Call(request.method, path, body))
        for fault in self._faults:
            if fault[0] == request.method and path.endswith(fault[1]):
                self._faults.remove(fault)
                if fault[2] is not None:
                    return fault[2]
                if request.extensions["timeout"]["read"] is None:
                    raise AssertionError("this call would wait for good")
                raise httpx.ReadTimeout("", request=request)
        if path == "/api/vms" and request.method == "POST":
            if body["name"] in self.vms:
                return _error(409, "vm_name_taken")
            self.add_vm(body["name"], "creating").request = body
            return httpx.Response(202, json={"name": body["name"]}, headers=_HEADERS)
        name, _, action = path.removeprefix("/api/vms/").partition("/")
        vm = self.vms.get(name)
        if vm is None:
            return _error(404, "vm_not_found")
        if not action and request.method == "DELETE":
            del self.vms[name]
            self.deleted.append(name)
            return httpx.Response(202, headers=_HEADERS)
        if not action:
            return self._get(vm)
        if action == "wake" and vm.state == "hibernated":
            if vm.sync_pending:
                vm.sync_pending -= 1
                why = f"conflict: VM {vm.name}: sync pending to remote storage"
                return _error(409, "invalid_state_transition", message=why)
            if vm.no_wake:
                return _error(409, "invalid_state_transition", message=vm.no_wake)
            if self.wake_first:
                vm.state = "running"
        if vm.state == {"resume": "paused", "wake": "hibernated"}.get(action):
            vm.state = "running"
            return httpx.Response(204 if action == "wake" else 200, headers=_HEADERS)
        if vm.state != "running" or action in ("resume", "wake"):
            return _error(409, "invalid_state_transition")
        if action == "exec":
            headers = {"content-type": "text/event-stream", "x-cove-exec-encoding": "json"}
            return httpx.Response(200, headers={**_HEADERS, **headers}, stream=_Exec(vm, body))
        return self._file(vm, request)

    def _get(self, vm: Vm) -> httpx.Response:
        state = vm.state
        if state == "creating":  # one poll sees it being made; the next finds it ready
            vm.state = self.new_vm_state
        at = "2026-01-01T00:00:00Z"
        return httpx.Response(
            200,
            headers=_HEADERS,
            json={
                "auto_pause_policy": {"type": "auto_pause", "idle_timeout_secs": 600},
                "created_at": at,
                "updated_at": at,
                "disk_size_gb": 10,
                "image": "stand-in",
                "mac_address": "02:00:00:00:00:01",
                "memory_mb": 2048,
                "vcpus": 2,
                "name": vm.name,
                "state": state,
                "vm_id": "0199a000-0000-7000-8000-000000000000",
            },
        )

    def _file(self, vm: Vm, request: httpx.Request) -> httpx.Response:
        path = request.url.params["path"]
        target = vm.root / path.lstrip("/")
        parents = [p for p in target.parents if vm.root in p.parents]
        if any(p.is_symlink() or (p.exists() and not p.is_dir()) for p in parents):
            return _error(422, "file_not_regular")
        if target.is_symlink() or target.is_dir():
            return _error(422, "file_not_regular")
        if not (target.parent if request.method == "PUT" else target).exists():
            return _error(404, "file_not_found")
        if request.method == "GET":
            return httpx.Response(200, headers=_HEADERS, content=target.read_bytes())
        data = request.content
        target.write_bytes(data)
        done = {
            "path": path,
            "size": len(data),
            "mode": 0o644,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        return httpx.Response(200, headers=_HEADERS, json=done)


class _Exec(httpx.SyncByteStream):
    """One command and its events. Closing it early kills the command, as Cove does."""

    def __init__(self, vm: Vm, body: dict[str, Any]) -> None:
        self._vm = vm
        self._body = body
        self._process: subprocess.Popen[bytes] | None = None

    def _to_host(self, text: str) -> str:
        return _GUEST_PATH.sub(lambda _: f"{self._vm.root}/", text)

    def __iter__(self) -> Iterator[bytes]:
        asked = self._body.get("cwd")
        cwd = self._to_host(asked) if asked else f"{self._vm.root}/root"
        if not Path(cwd).is_dir():
            yield _event("error", {"error": f"cwd {asked!r} does not exist or is not a directory"})
            return
        env = {
            "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]]),
            "HOME": f"{self._vm.root}/root",
            **{key: self._to_host(value) for key, value in (self._body.get("env") or {}).items()},
        }
        process = subprocess.Popen(
            [self._to_host(part) for part in self._body["command"]],
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        self._process = process
        events: queue.Queue[bytes | None] = queue.Queue()
        for kind, pipe in (("stdout", process.stdout), ("stderr", process.stderr)):
            threading.Thread(target=self._pump, args=(kind, pipe, events), daemon=True).start()
        deadline = time.monotonic() + (self._body.get("timeout_secs") or 30)
        timed_out = False
        still_open = 2
        while still_open:
            try:
                left = None if timed_out else max(0.0, deadline - time.monotonic())
                event = events.get(timeout=left)
            except queue.Empty:
                timed_out = True
                self._kill()
                continue
            if event is None:
                still_open -= 1
            else:
                yield event
                if self._vm.cut_next:
                    self._vm.cut_next = False
                    raise httpx.ReadError("connection lost")
        code = process.wait()
        if code < 0:
            code = -1  # all that Cove says about a signal
        yield _event("exit", {"code": 124 if timed_out else code, "timed_out": timed_out})

    def _pump(self, kind: str, pipe: IO[bytes], events: queue.Queue[bytes | None]) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        while chunk := os.read(pipe.fileno(), 65536):
            text = decoder.decode(chunk).replace(str(self._vm.root), "")
            events.put(_event(kind, text))
        pipe.close()
        events.put(None)

    def _kill(self) -> None:
        if self._process is not None:
            try:
                os.killpg(self._process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass  # it has already gone (macOS answers EPERM for a group of zombies)

    def close(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._kill()
            self._process.wait()


def _event(kind: str, data: object) -> bytes:
    return f"event: {kind}\ndata: {json.dumps(data)}\n\n".encode()


def _error(
    status: int, code: str, headers: dict[str, str] | None = None, message: str = ""
) -> httpx.Response:
    body = {"code": code, "message": message or code}
    return httpx.Response(status, json=body, headers={**_HEADERS, **(headers or {})})
