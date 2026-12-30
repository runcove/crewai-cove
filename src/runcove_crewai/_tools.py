"""The tools a crew gets, and the VM behind them."""

from __future__ import annotations

import asyncio
import codecs
import sys
from builtins import type as type_
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Literal

from cove_sdk import (
    CoveAPIError,
    CoveClient,
    CoveError,
    FileNotRegularError,
    RateLimitError,
    ServerError,
    VmFileNotFoundError,
)
from crewai.tools import BaseTool, ToolFailure
from pydantic import BaseModel, Field, PrivateAttr

from ._machine import OUTPUT_LIMIT, LostCommand, Machine, Result
from ._vm import check_name_prefix, client_from_env, create_vm, delete_vm, wake_vm


@contextmanager
def cove_tools(
    vm: str | None = None,
    *,
    image: str | None = None,
    cpus: int | None = None,
    memory_mb: int | None = None,
    disk_size_gb: int | None = None,
    team: str | None = None,
    max_lifetime_secs: int | None = None,
    name_prefix: str | None = None,
    ready_timeout_s: float = 300.0,
    workspace: str = "/workspace",
    env: Mapping[str, str] | None = None,
    cove: CoveClient | None = None,
) -> Iterator[list[BaseTool]]:
    """CrewAI tools that work in one Cove VM, made here and deleted when the block ends.

    ``vm`` names a VM of yours to use instead. It is woken if Cove paused it for being idle, but
    never stopped or deleted, and the options that describe a new VM are refused with it. ``env``
    is set for every command. Without ``cove`` the connection comes from ``COVE_API_URL`` and
    ``COVE_API_KEY`` (or ``COVE_API_KEY_FILE``).

    Cove itself deletes a VM made here after ``max_lifetime_secs`` (3600 or more; 4 hours if you do
    not say), so a program
    that is killed leaves nothing behind for long.
    """
    if not workspace.startswith("/"):
        raise ValueError("workspace must be an absolute path")
    wanted: dict[str, Any] = {
        "image": image,
        "cpus": cpus,
        "memory_mb": memory_mb,
        "disk_size_gb": disk_size_gb,
        "team": team,
    }
    request = {key: value for key, value in wanted.items() if value is not None}
    given = {**request, "max_lifetime_secs": max_lifetime_secs, "name_prefix": name_prefix}
    only_new = [key for key, value in given.items() if value is not None]
    if vm is not None and only_new:
        raise ValueError(f"{', '.join(only_new)}: only for a new VM, not with vm=")
    max_lifetime_secs = 4 * 60 * 60 if max_lifetime_secs is None else max_lifetime_secs
    name_prefix = "crew" if name_prefix is None else name_prefix
    check_name_prefix(name_prefix)
    if max_lifetime_secs < 3600:
        raise ValueError("max_lifetime_secs must be at least 3600")

    client = client_from_env() if cove is None else cove
    try:
        if vm is None:
            request["ttl_policy"] = {"max_lifetime_secs": max_lifetime_secs}
            name = create_vm(
                client, name_prefix=name_prefix, ready_timeout=ready_timeout_s, request=request
            )
        else:
            name = vm
            state = wake_vm(client, name)
            if state != "running":
                raise CoveError(f"VM {name} is {state}; start it first")
        machine: Machine | None = None
        try:
            machine = Machine(client, name, workspace=workspace, env=env or {})
            machine.prepare()
            tools: list[_CoveTool] = [RunCommand(), RunPython(), Files()]
            for tool in tools:
                tool._machine = machine
            yield list(tools)
        finally:
            if machine is not None:
                machine.open = False
            if vm is None:
                delete_vm(client, name)
    finally:
        if cove is None:
            client.close()


def never_cache(_args: Any = None, _result: Any = None) -> bool:
    """CrewAI answers a repeated call from its cache. Here the second answer may differ."""
    return False


class _CoveTool(BaseTool):
    cache_function: Any = never_cache
    max_usage_count: int | None = sys.maxsize
    """No limit in practice. CrewAI runs the calls of one message side by side unless a tool has a
    limit, and "write a.py" and "run a.py" must keep their order."""
    _machine: Machine = PrivateAttr()

    async def _arun(self, **arguments: Any) -> Any:
        return await asyncio.to_thread(self._run, **arguments)

    def _safely(self, work: Callable[[], str | ToolFailure]) -> str | ToolFailure:
        """Report a problem instead of raising it: CrewAI may run a tool that raises again."""
        if not self._machine.open:
            return ToolFailure(message="The VM is gone: the cove_tools block has ended.")
        try:
            return work()
        except LostCommand as exc:
            seen = f"It printed:\n{exc.output}" if exc.output else "Nothing it printed has arrived."
            return ToolFailure(
                message=f"Cove lost contact with the command: {exc}. It may have run, in part or "
                f"in full: look before you run it again. {seen}",
                code=exc.code,
                retryable=False,
            )
        except CoveError as exc:
            return ToolFailure(
                message=f"Cove could not do this: {exc}",
                code=exc.code if isinstance(exc, CoveAPIError) else None,
                retryable=isinstance(exc, (RateLimitError, ServerError)),
            )

    def _command(self, argv: list[str], timeout_secs: int) -> str:
        return _report(self._machine.run(argv, timeout_secs=timeout_secs), timeout_secs)


_Timeout = Field(
    default=300, ge=1, le=86_400, description="Seconds after which it is stopped. Default 300."
)


class CommandInput(BaseModel):
    command: str = Field(description="The shell command.")
    timeout_secs: int = _Timeout


class RunCommand(_CoveTool):
    name: str = "cove_run_command"
    description: str = (
        "Run a shell command on a Linux machine of your own, as root, and get its exit code and "
        "output. Files stay between calls; the working directory and variables do not. It cannot "
        "ask you for input. Start a server or other long job in the background, with its output "
        "going to a file."
    )
    args_schema: type_[BaseModel] = CommandInput

    def _run(self, command: str, timeout_secs: int = 300) -> Any:
        return self._safely(lambda: self._command(["sh", "-c", command], timeout_secs))


class PythonInput(BaseModel):
    code: str = Field(description="The Python program. Print what you want to see.")
    timeout_secs: int = _Timeout


class RunPython(_CoveTool):
    name: str = "cove_run_python"
    description: str = (
        "Run a Python 3 program on the same machine as cove_run_command, and get its exit code "
        "and output. Each call is a new program: only files stay between calls."
    )
    args_schema: type_[BaseModel] = PythonInput

    def _run(self, code: str, timeout_secs: int = 300) -> Any:
        return self._safely(lambda: self._command(["python3", "-u", "-c", code], timeout_secs))


class FilesInput(BaseModel):
    action: Literal["read", "write", "list"] = Field(
        description="read a text file, write a text file (replacing it), or list a folder."
    )
    path: str = Field(default=".", description="A path, from the workspace folder or absolute.")
    content: str | None = Field(default=None, description="For write: the whole new text.")


class Files(_CoveTool):
    name: str = "cove_files"
    description: str = (
        "Read, write or list files on the same machine as cove_run_command. Writing makes missing "
        "folders."
    )
    args_schema: type_[BaseModel] = FilesInput

    def _run(self, action: str, path: str = ".", content: str | None = None) -> Any:
        if path.split("/")[0] == "~":  # only a shell knows it: here it would be a folder's name
            return ToolFailure(message="~ is not expanded here: write the whole path, as /root/x")
        if action == "write":
            if content is None:
                return ToolFailure(message="Give content to write; an empty text is allowed.")
            return self._safely(lambda: self._write(path, content))
        if action == "read":
            return self._safely(lambda: self._read(path))
        return self._safely(lambda: self._list(path))

    def _write(self, path: str, content: str) -> str | ToolFailure:
        full = self._machine.path(path)
        try:
            self._machine.write(path, content.encode())
        except FileNotRegularError:
            return ToolFailure(
                message=f"Cannot write {full}: it is a folder, or part of its path is a file."
            )
        return f"Wrote {full}."

    def _read(self, path: str) -> str | ToolFailure:
        full = self._machine.path(path)
        try:
            data, size = self._machine.read(path, OUTPUT_LIMIT)
        except VmFileNotFoundError:
            return ToolFailure(message=f"There is no file {full}.")
        except FileNotRegularError:
            return ToolFailure(message=f"{full} is not a file. Use list for a folder.")
        whole = len(data) == size
        try:
            # A cut can fall inside a character.
            text = codecs.getincrementaldecoder("utf-8")().decode(data, final=whole)
        except UnicodeDecodeError:
            text = "\0"
        if "\0" in text:
            return ToolFailure(message=f"{full} is not a text file.")
        if whole:
            return text
        return f"{text}\n[Only the start: the file has {size} bytes. Use a command for the rest.]"

    def _list(self, path: str) -> str | ToolFailure:
        full = self._machine.path(path)
        # Whole paths: a bare name, given to another action, would be taken from the workspace.
        find = ["find", f"{full.rstrip('/')}/", "-mindepth", "1", "-maxdepth", "1"]
        result = self._machine.run([*find, "-exec", "ls", "-ld", "--", "{}", "+"], timeout_secs=60)
        if result.exit_code != 0:
            return ToolFailure(message=result.output.strip() or f"Could not list {full}.")
        return result.output or f"{full} is empty."


def _report(result: Result, timeout_secs: int) -> str:
    if result.timed_out:
        first = f"Stopped after {timeout_secs} seconds."
    else:
        first = f"Exit code {result.exit_code}."
    return f"{first}\n{result.output}" if result.output else f"{first} No output."
