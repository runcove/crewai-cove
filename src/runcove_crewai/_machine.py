"""Commands and files in one running VM."""

from __future__ import annotations

import posixpath
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TypeVar

from cove_sdk import (
    CoveAPIError,
    CoveClient,
    CoveError,
    ExecError,
    ExecExit,
    ExecPaused,
    ExecStderr,
    ExecStdout,
    FileNotRegularError,
    VmFileNotFoundError,
)

from ._vm import ANSWER_TIMEOUT_S, may_have_run, when_awake

T = TypeVar("T")

OUTPUT_LIMIT = 20_000
"""Characters of output or of a file that a tool gives the model. The middle goes first."""
_GRACE_S = 15.0
"""How much longer than the server we wait before giving up on an answer."""


@dataclass
class Result:
    output: str
    exit_code: int
    timed_out: bool = False


_IN_WORKSPACE = (
    "sh",
    "-c",
    '[ -d "$1" ] || mkdir -p -- "$1"; cd -- "$1" && shift && exec "$@"',
    "sh",
)
"""Starts a command in a folder, given as its first argument. Cove's own ``cwd`` must exist, so once
an agent had deleted the workspace no command would run, not even one to make it again."""


class LostCommand(CoveError):
    """A command that may have run, with what it printed before contact was lost."""

    def __init__(self, exc: CoveError, output: str = "") -> None:
        super().__init__(str(exc))
        self.output = output
        self.code = exc.code if isinstance(exc, CoveAPIError) else None


class Machine:
    def __init__(
        self, cove: CoveClient, name: str, *, workspace: str, env: Mapping[str, str]
    ) -> None:
        self._cove = cove
        self.name = name
        self.workspace = workspace
        self._env = dict(env)
        self.open = True

    def prepare(self) -> None:
        made = self.run(["true"], timeout_secs=60)
        if made.exit_code != 0:
            raise CoveError(f"could not create {self.workspace}: {made.output.strip()}")

    def run(self, argv: list[str], *, timeout_secs: int) -> Result:
        """Run a command to its end. It is never sent twice once it may have started."""
        output = _Ends(OUTPUT_LIMIT)
        try:
            return self._run(argv, timeout_secs, output)
        except CoveError as exc:
            if may_have_run(exc):
                raise LostCommand(exc, output.text()) from exc
            raise

    def _run(self, argv: list[str], timeout_secs: int, output: _Ends) -> Result:
        stream = when_awake(
            self._cove,
            self.name,
            lambda: self._cove.vms.exec(
                self.name,
                command=[*_IN_WORKSPACE, self.workspace, *argv],
                timeout_secs=timeout_secs,
                env=self._env or None,
                timeout=timeout_secs + _GRACE_S,
            ).__enter__(),
        )
        try:
            for event in stream:
                if isinstance(event, (ExecStdout, ExecStderr)):
                    output.add(event.data)
                elif isinstance(event, ExecExit):
                    return Result(output.text(), event.code, event.timed_out)
                elif isinstance(event, ExecError):
                    raise CoveError(event.error)
                elif isinstance(event, ExecPaused):
                    raise CoveError(f"the VM is no longer running ({event.new_state})")
        finally:
            stream.__exit__(None, None, None)
        raise CoveError("the server closed the command's output early")

    def path(self, path: str) -> str:
        return posixpath.normpath(posixpath.join(self.workspace, path))

    def read(self, path: str, limit: int) -> tuple[bytes, int]:
        """The first ``limit`` bytes of a file, and its whole size."""

        def start(real: str) -> tuple[bytes, int]:
            data = bytearray()
            files = self._cove.vms.files
            with files.download(self.name, real, timeout=ANSWER_TIMEOUT_S) as download:
                for chunk in download:
                    data += chunk
                    if len(data) >= limit:
                        break
                return bytes(data[:limit]), download.size

        return self._on_file(self.path(path), start)

    def write(self, path: str, data: bytes) -> None:
        target = self.path(path)

        def upload(real: str) -> None:
            self._cove.vms.files.upload(self.name, real, data, timeout=ANSWER_TIMEOUT_S)

        try:
            self._on_file(target, upload)
        except VmFileNotFoundError:
            folder = posixpath.dirname(target)
            made = self.run(["mkdir", "-p", "--", folder], timeout_secs=60)
            if made.exit_code != 0:
                raise CoveError(f"could not create {folder}: {made.output.strip()}") from None
            self._on_file(target, upload)

    def _on_file(self, path: str, call: Callable[[str], T]) -> T:
        """Run a file call on ``path``, following symlinks, which Cove's file API refuses to do."""
        try:
            return when_awake(self._cove, self.name, lambda: call(path), unavailable=True)
        except FileNotRegularError:
            found = self.run(["readlink", "-f", "--", path], timeout_secs=60)
            real = found.output.removesuffix("\n")
            if found.exit_code != 0 or not real or real == path:
                raise
        return when_awake(self._cove, self.name, lambda: call(real), unavailable=True)


@dataclass
class _Ends:
    """The start and the end of a text too long to keep."""

    limit: int
    _head: str = ""
    _tail: deque[str] = field(default_factory=deque)
    _tail_size: int = 0
    _dropped: int = 0

    def add(self, text: str) -> None:
        half = self.limit // 2
        room = half - len(self._head)
        self._head += text[:room]
        rest = text[room:]
        if not rest:
            return
        self._tail.append(rest)
        self._tail_size += len(rest)
        while self._tail_size - len(self._tail[0]) >= half:
            gone = len(self._tail.popleft())
            self._tail_size -= gone
            self._dropped += gone

    def text(self) -> str:
        tail = "".join(self._tail)
        extra = max(0, len(tail) - self.limit // 2)
        dropped = self._dropped + extra
        note = f"\n[{dropped} characters left out here]\n" if dropped else ""
        return self._head + note + tail[extra:]
