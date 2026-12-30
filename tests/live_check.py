"""Check the tools against a real Cove server, with one VM of its own. Not run by pytest.

    python tests/live_check.py --name-prefix crew

It reads the same settings as the tools and deletes the VM at the end.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

os.environ.update(
    CREWAI_DISABLE_TELEMETRY="true", CREWAI_TRACING_ENABLED="false", CREWAI_TESTING="true"
)

from cove_sdk import NotFoundError
from crewai.tools import ToolFailure

from runcove_crewai import _vm, cove_tools

failed: list[str] = []


def check(what: str, ok: bool, seen: object = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {what}{'' if ok else f': {seen!r}'}", flush=True)
    if not ok:
        failed.append(what)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the tools against a real server.")
    parser.add_argument("--name-prefix", default="crew")
    parser.add_argument("--image")
    args = parser.parse_args()
    log = logging.getLogger("runcove_crewai")
    log.setLevel(logging.INFO)
    log.addHandler(logging.StreamHandler(sys.stdout))
    cove = _vm.client_from_env()
    began = time.monotonic()
    with cove_tools(
        cove=cove,
        image=args.image,
        cpus=2,
        memory_mb=2048,
        max_lifetime_secs=3600,
        name_prefix=args.name_prefix,
        env={"GREETING": "hi there"},
    ) as (command, python, files):
        print(f"     the VM was ready after {time.monotonic() - began:.0f} seconds")
        name = command._machine.name  # type: ignore[attr-defined]
        seen = command.run(command="pwd; echo $GREETING; exit 3")
        check(
            "a command runs in the workspace", seen == "Exit code 3.\n/workspace\nhi there\n", seen
        )
        seen = command.run(command="sleep 35; echo late")
        check("a command may outlast 30 seconds", seen == "Exit code 0.\nlate\n", seen)
        began = time.monotonic()
        seen = command.run(command="echo first; sleep 60", timeout_secs=2)
        quick = time.monotonic() - began < 10
        check("a slow command is stopped", quick and seen.startswith("Stopped after 2"), seen)
        seen = files.run(action="write", path="new/folder/n.txt", content="4\n5\né\n")
        check(
            "a file is written in a new folder", seen == "Wrote /workspace/new/folder/n.txt.", seen
        )
        seen = python.run(code="print(open('new/folder/n.txt', encoding='utf-8').read())")
        check("Python sees the file", seen == "Exit code 0.\n4\n5\né\n\n", seen)
        command.run(command="ln -s new/folder linked; head -c 9 /dev/zero > zeros")
        seen = files.run(action="read", path="linked/n.txt")
        check("a link is followed", seen == "4\n5\né\n", seen)
        seen = files.run(action="list")
        check("a folder is listed", "linked" in str(seen) and "zeros" in str(seen), seen)
        for path, words in (("none", "no file"), ("new", "Use list"), ("zeros", "not a text")):
            seen = files.run(action="read", path=path)
            check(f"reading '{path}' says why not", words in getattr(seen, "message", ""), seen)
        cove.vms.pause(name)  # as Cove does when a VM is idle
        seen = command.run(command="echo awake")
        check("a paused VM is woken by the next command", seen == "Exit code 0.\nawake\n", seen)
        cove.vms.pause(name)
        seen = files.run(action="read", path="linked/n.txt")
        check("a paused VM is woken by the next file read", seen == "4\n5\né\n", seen)
        command.run(command="rm -rf /workspace")
        seen = command.run(command="pwd")
        check("a deleted workspace is made again", seen == "Exit code 0.\n/workspace\n", seen)
        seen = command.run(command="kill -9 $$")
        check("a signal gives exit code -1", str(seen).startswith("Exit code -1."), seen)
        seen = python.run(code="import time; print('first'); time.sleep(60)", timeout_secs=2)
        check("Python output survives the limit", str(seen).endswith("\nfirst\n"), seen)
        seen = python.run(code="print('x' * 100_000)")
        check("long output is cut", "characters left out here" in seen and len(seen) < 20_100)
    check("the tools say when the VM is gone", isinstance(command.run(command="true"), ToolFailure))
    state = "there"
    for _ in range(60):
        try:
            state = str(cove.vms.get(name).state)
        except NotFoundError:
            state = "gone"
        if state in ("gone", "deleted"):
            break
        time.sleep(1)
    check("the VM is deleted", state in ("gone", "deleted"), state)
    cove.close()
    print(f"{len(failed)} failed" if failed else "all passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
