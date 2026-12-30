"""What each tool does, and what the model is told when it cannot."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from crewai.tools import BaseTool, ToolFailure
from stand_in import StandInCove

from runcove_crewai import cove_tools

Tools = dict[str, BaseTool]


def failure(answer: object) -> str:
    assert isinstance(answer, ToolFailure), answer
    return answer.message


def test_a_command_gives_its_exit_code_and_output(tools: Tools) -> None:
    answer = tools["cove_run_command"].run(command="echo $GREETING; echo oops >&2; exit 3")
    first, *rest = answer.splitlines()
    assert first == "Exit code 3." and sorted(rest) == ["hi there", "oops"]
    assert tools["cove_run_command"].run(command="true") == "Exit code 0. No output."


def test_files_stay_between_calls_and_tools(tools: Tools) -> None:
    tools["cove_files"].run(action="write", path="new/folder/n.txt", content="4\n5\n")
    code = "print(sum(int(n) for n in open('new/folder/n.txt')))"
    assert tools["cove_run_python"].run(code=code) == "Exit code 0.\n9\n"
    tools["cove_run_command"].run(command="echo 6 >> new/folder/n.txt")
    assert tools["cove_files"].run(action="read", path="new/folder/n.txt") == "4\n5\n6\n"
    assert "n.txt" in tools["cove_files"].run(action="list", path="/workspace/new/folder")


def test_a_command_past_its_limit_is_stopped(tools: Tools) -> None:
    began = time.monotonic()
    answer = tools["cove_run_command"].run(command="echo first; sleep 60", timeout_secs=1)
    assert answer == "Stopped after 1 seconds.\nfirst\n"
    assert time.monotonic() - began < 10


def test_long_output_keeps_its_start_and_end(tools: Tools) -> None:
    code = "print('start'); print('x' * 100_000); print('end')"
    answer = tools["cove_run_python"].run(code=code)
    assert answer.startswith("Exit code 0.\nstart\n") and answer.endswith("x\nend\n")
    assert "[80011 characters left out here]" in answer and len(answer) < 20_100


def test_a_long_file_is_cut_and_says_so(tools: Tools) -> None:
    tools["cove_files"].run(action="write", path="long", content="é" * 20_001)
    answer = tools["cove_files"].run(action="read", path="long")
    assert answer.startswith("é" * 10_000 + "\n[Only the start: the file has 40002 bytes.")


def test_a_link_is_followed(tools: Tools) -> None:
    tools["cove_run_command"].run(command="mkdir real; echo one > real/f; ln -s real linked")
    assert tools["cove_files"].run(action="read", path="linked/f") == "one\n"
    tools["cove_files"].run(action="write", path="linked/f", content="two")
    assert tools["cove_files"].run(action="read", path="real/f") == "two"


def test_a_listed_name_is_one_the_other_actions_take(tools: Tools) -> None:
    files, command = tools["cove_files"], tools["cove_run_command"]
    command.run(command="mkdir -p sub/dir none; echo top > f; echo deep > sub/f; echo > sub/.h")
    command.run(command="ln -s sub linked; ln -s gone sub/link; echo > 'sub/a b'")
    for path in ("sub", "sub/", "/workspace/sub", "linked"):
        folder = "/workspace/linked" if path == "linked" else "/workspace/sub"
        lines = files.run(action="list", path=path).splitlines()
        names = [line[line.index("/workspace") :] for line in lines]
        expected = [".h", "a b", "dir", "f", "link -> gone"]
        assert sorted(names) == [f"{folder}/{name}" for name in expected]
        assert files.run(action="read", path=f"{folder}/f") == "deep\n"
    assert " /etc\n" in files.run(action="list", path="/")
    assert files.run(action="list", path="none") == "/workspace/none is empty."
    assert "Not a directory" in failure(files.run(action="list", path="f"))


def test_a_tilde_is_refused_and_not_taken_for_a_folder(tools: Tools) -> None:
    files = tools["cove_files"]
    for path in ("~", "~/x"):
        for action in ("read", "write", "list"):
            answer = failure(files.run(action=action, path=path, content="x"))
            assert answer.startswith("~ is not expanded here")
    assert files.run(action="list") == "/workspace is empty."
    files.run(action="write", path="~name", content="x")
    assert files.run(action="read", path="~name") == "x"


def test_the_model_is_told_what_was_wrong_with_a_path(tools: Tools) -> None:
    files = tools["cove_files"]
    tools["cove_run_command"].run(command="mkdir folder; printf 'a\\0b' > data; echo x > file")
    assert failure(files.run(action="read", path="no")) == "There is no file /workspace/no."
    assert "Use list for a folder" in failure(files.run(action="read", path="folder"))
    assert "not a text file" in failure(files.run(action="read", path="data"))
    assert "no" in failure(files.run(action="list", path="no"))
    assert "Give content" in failure(files.run(action="write", path="new"))
    assert "is a file" in failure(files.run(action="write", path="file/x", content=""))
    assert "is a folder" in failure(files.run(action="write", path="folder", content=""))


def test_a_command_that_may_have_started_is_not_sent_again(
    server: StandInCove, tools: Tools
) -> None:
    before = len(server.execs())
    server.fail_next("POST", "/exec", 503, "unavailable")
    answer = tools["cove_run_command"].run(command="echo once")
    assert isinstance(answer, ToolFailure) and answer.code == "unavailable"
    assert not answer.retryable and "may have run" in answer.message
    assert len(server.execs()) == before + 1


def test_a_command_that_was_cut_off_shows_what_it_printed(
    server: StandInCove, tools: Tools
) -> None:
    (vm,) = server.vms.values()
    vm.cut_next = True
    before = len(server.execs())
    answer = tools["cove_run_command"].run(command="echo first; sleep 60")
    assert "may have run" in failure(answer) and "first\n" in failure(answer)
    assert not answer.retryable and len(server.execs()) == before + 1


def test_a_command_that_did_not_start_is_not_said_to_have_run(
    server: StandInCove, tools: Tools
) -> None:
    server.fail_next("POST", "/exec", 403, "scope_denied")
    assert "may have run" not in failure(tools["cove_run_command"].run(command="true"))


def test_a_deleted_workspace_is_made_again(tools: Tools) -> None:
    run = tools["cove_run_command"]
    assert run.run(command="rm -rf /workspace") == "Exit code 0. No output."
    assert run.run(command="pwd") == "Exit code 0.\n/workspace\n"


def test_python_output_survives_the_time_limit(tools: Tools) -> None:
    code = "import time; print('first'); time.sleep(60)"
    answer = tools["cove_run_python"].run(code=code, timeout_secs=1)
    assert answer == "Stopped after 1 seconds.\nfirst\n"


def test_a_profile_does_not_change_the_environment(server: StandInCove) -> None:
    with cove_tools(cove=server.client(), env={"GREETING": "mine"}) as tools:
        (vm,) = server.vms.values()
        Path(vm.root, "root/.profile").write_text("GREETING=theirs\n")
        assert tools[0].run(command="echo $GREETING") == "Exit code 0.\nmine\n"


def test_a_long_file_that_is_not_utf_8_is_refused(tools: Tools) -> None:
    code = "open('latin', 'wb').write('é'.encode('latin-1') + b'x' * 30_000)"
    tools["cove_run_python"].run(code=code)
    assert "not a text file" in failure(tools["cove_files"].run(action="read", path="latin"))


def test_a_refused_command_waits_and_then_runs(
    server: StandInCove, tools: Tools, waits: list[float]
) -> None:
    server.fail_next("POST", "/exec", 429, "rate_limited", retry_after="3")
    assert tools["cove_run_command"].run(command="echo ran") == "Exit code 0.\nran\n"
    assert waits[-1] == 3


def test_a_vm_that_stopped_is_reported(server: StandInCove, tools: Tools) -> None:
    (vm,) = server.vms.values()
    vm.state = "stopped"
    assert "Cove could not do this" in failure(tools["cove_run_command"].run(command="true"))


def test_a_tool_kept_after_the_block_says_the_vm_is_gone(server: StandInCove) -> None:
    with cove_tools(cove=server.client()) as tools:
        pass
    assert "has ended" in failure(tools[0].run(command="true"))


def test_the_workspace_can_be_elsewhere(server: StandInCove) -> None:
    with cove_tools(cove=server.client(), workspace="/tmp/job") as tools:
        assert tools[0].run(command="pwd") == "Exit code 0.\n/tmp/job\n"


@pytest.mark.parametrize("seconds", [0, 100_000])
def test_a_limit_the_server_would_refuse_is_refused_first(tools: Tools, seconds: int) -> None:
    with pytest.raises(ValueError, match="timeout_secs"):
        tools["cove_run_command"].run(command="true", timeout_secs=seconds)


def test_the_stand_in_leaves_nothing_behind(server: StandInCove) -> None:
    client = server.client()
    with cove_tools(cove=client) as tools:
        (vm,) = server.vms.values()
        tools[0].run(command="echo x > /tmp/y")
        assert Path(vm.root, "tmp/y").read_text() == "x\n"
