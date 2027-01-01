"""Who makes the VM, who deletes it, and what happens when something goes wrong."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from conftest import NO_WAKE
from cove_sdk import ConflictError, CoveAPIError, CoveConfigError, CoveError
from stand_in import StandInCove

from runcove_crewai import _vm, cove_tools


def test_the_block_makes_one_vm_and_deletes_it(server: StandInCove) -> None:
    with cove_tools(
        cove=server.client(), image="fedora-44", cpus=2, memory_mb=2048, disk_size_gb=20, team="a"
    ) as tools:
        (vm,) = server.vms.values()
        for tool in tools[:1] * 2:
            tool.run(command="true")
        assert list(server.vms) == [vm.name]
    assert vm.request == {
        "name": vm.name,
        "image": "fedora-44",
        "cpus": 2,
        "memory_mb": 2048,
        "disk_size_gb": 20,
        "team": "a",
        "ttl_policy": {"max_lifetime_secs": 14_400},
    }
    assert vm.name.startswith("crew-")
    assert server.deleted == [vm.name] and not server.vms


def test_an_error_in_the_block_still_deletes_the_vm(server: StandInCove) -> None:
    with pytest.raises(KeyboardInterrupt), cove_tools(cove=server.client()):
        raise KeyboardInterrupt
    assert len(server.deleted) == 1 and not server.vms


def test_your_own_vm_is_used_and_left_alone(server: StandInCove) -> None:
    server.add_vm("mine")
    with cove_tools("mine", cove=server.client()) as tools:
        assert tools[0].run(command="pwd") == "Exit code 0.\n/workspace\n"
    assert server.vms["mine"].state == "running" and not server.deleted
    assert not any(call.path == "/api/vms" for call in server.calls)


@pytest.mark.parametrize("state", ["paused", "hibernated"])
def test_an_idle_vm_is_woken_by_the_next_call(server: StandInCove, state: str) -> None:
    vm = server.add_vm("mine", state)
    with cove_tools("mine", cove=server.client()) as tools:
        run, _, files = tools
        vm.state = state
        assert run.run(command="echo x > n; cat n") == "Exit code 0.\nx\n"
        vm.state = state
        assert files.run(action="read", path="n") == "x\n"
        vm.state = "stopped"
        assert "invalid_state_transition" in str(run.run(command="true"))
    assert vm.state == "stopped" and not server.deleted


def test_a_command_whose_vm_could_not_be_woken_did_not_run(server: StandInCove) -> None:
    vm = server.add_vm("mine")
    with cove_tools("mine", cove=server.client()) as tools:
        vm.state = "paused"
        server.fail_next("POST", "/resume", 500, "internal")
        answer = str(tools[0].run(command="true"))
    assert "did not run" in answer and "may have run" not in answer


@pytest.mark.parametrize(("state", "call"), [("paused", "/resume"), ("hibernated", "/wake")])
def test_a_wake_refused_for_want_of_room_says_so_at_once(
    server: StandInCove, monkeypatch: pytest.MonkeyPatch, state: str, call: str
) -> None:
    monkeypatch.setattr(_vm, "_WAKE_TIMEOUT_S", 5.0)
    vm = server.add_vm("mine")
    reason = {"code": "ram_headroom_exceeded", "requested_mb": 4096, "headroom_mb": 512}
    with cove_tools("mine", cove=server.client()) as tools:
        vm.state = state
        server.deny_next("POST", call, reason)
        answer = str(tools[0].run(command="true"))
    assert "did not run" in answer and "ram_headroom_exceeded" in answer
    assert vm.state == state


def test_a_wake_that_someone_else_was_quicker_with_is_fine(server: StandInCove) -> None:
    vm = server.add_vm("mine")
    with cove_tools("mine", cove=server.client()) as tools:
        vm.state = "paused"
        server.fail_next("POST", "/resume", 409, "invalid_state_transition")
        assert tools[0].run(command="echo x") == "Exit code 0.\nx\n"


def test_a_vm_that_cove_will_not_wake_is_told_at_once_in_its_words(
    server: StandInCove, monkeypatch: pytest.MonkeyPatch, waits: list[float]
) -> None:
    monkeypatch.setattr(_vm, "_WAKE_TIMEOUT_S", 5.0)
    vm = server.add_vm("mine")
    with cove_tools("mine", cove=server.client()) as tools:
        run, _, files = tools
        vm.state, vm.no_wake = "hibernated", NO_WAKE
        answer = str(run.run(command="true"))
        assert "did not run" in answer and NO_WAKE in answer
        assert waits == [1.0, 1.0]
        assert NO_WAKE in str(files.run(action="read", path="n"))
    with pytest.raises(ConflictError) as caught, cove_tools("mine", cove=server.client()):
        pass
    assert NO_WAKE in str(caught.value) and vm.state == "hibernated"
    assert sum(call.path.endswith("/wake") for call in server.calls) == 6


def test_a_vm_whose_disk_cove_still_stores_is_waited_for(
    server: StandInCove, waits: list[float]
) -> None:
    vm = server.add_vm("mine")
    with cove_tools("mine", cove=server.client()) as tools:
        vm.state, vm.sync_pending = "hibernated", 4
        waits.clear()
        assert tools[0].run(command="echo x") == "Exit code 0.\nx\n"
    assert waits == [2.0] * 4 and vm.sync_pending == 0


def test_a_disk_that_cove_does_not_get_stored_ends_at_the_limit_in_its_words(
    server: StandInCove, monkeypatch: pytest.MonkeyPatch, waits: list[float]
) -> None:
    monkeypatch.setattr(_vm, "_WAKE_TIMEOUT_S", 0.5)
    vm = server.add_vm("mine", "hibernated")
    vm.sync_pending = 10**9
    with pytest.raises(ConflictError, match="VM mine: sync pending to remote storage"):
        _vm.wake_vm(server.client(), "mine")
    assert len(waits) > 2 and vm.state == "hibernated"


def test_a_disk_that_waits_for_a_missing_image_is_no_short_wait(
    server: StandInCove, waits: list[float]
) -> None:
    vm = server.add_vm("mine", "hibernated")
    vm.no_wake = (
        "conflict: VM mine: sync pending to remote storage: the image it was made from (img) "
        "cannot be found or used here now; try again once it is back"
    )
    with (
        pytest.raises(ConflictError, match="once it is back"),
        cove_tools("mine", cove=server.client()),
    ):
        pass
    assert waits == [1.0, 1.0]


def test_a_vm_that_someone_else_wakes_at_the_same_moment_is_used(server: StandInCove) -> None:
    vm = server.add_vm("mine")
    with cove_tools("mine", cove=server.client()) as tools:
        vm.state = "hibernated"
        server.wake_first = True
        assert tools[0].run(command="echo x") == "Exit code 0.\nx\n"
        vm.state = "hibernated"  # refused, and still hibernated at the next look
        server.wake_first = False
        server.fail_next("POST", "/wake", 409, "invalid_state_transition")
        assert tools[0].run(command="echo x") == "Exit code 0.\nx\n"


def test_a_server_that_goes_silent_does_not_hold_a_file_call(server: StandInCove) -> None:
    server.add_vm("mine")
    with cove_tools("mine", cove=server.client()) as tools:
        files = tools[2]
        server.go_silent("PUT", "/files")
        assert "timed out" in str(files.run(action="write", path="n", content="x"))
        server.go_silent("GET", "/files")
        assert "timed out" in str(files.run(action="read", path="n"))
        files.run(action="write", path="n", content="x")
        assert files.run(action="read", path="n") == "x"


def test_your_own_vm_must_be_running(server: StandInCove) -> None:
    server.add_vm("mine", "stopped")
    with (
        pytest.raises(CoveError, match="mine is stopped"),
        cove_tools("mine", cove=server.client()),
    ):
        pass
    assert "mine" in server.vms


@pytest.mark.parametrize(
    "options",
    [
        {"vm": "mine", "cpus": 2},
        {"vm": "mine", "max_lifetime_secs": 7200},
        {"vm": "mine", "name_prefix": "crew"},
        {"name_prefix": "Not Good"},
        {"max_lifetime_secs": 60},
        {"workspace": "relative"},
    ],
)
def test_options_that_cannot_work_are_refused_at_once(
    server: StandInCove, options: dict[str, Any]
) -> None:
    with pytest.raises(ValueError), cove_tools(**options, cove=server.client()):
        pass
    assert not server.calls


def test_a_bad_env_leaves_no_vm(server: StandInCove) -> None:
    env: Any = ["not a mapping"]
    with pytest.raises(ValueError), cove_tools(env=env, cove=server.client()):
        pass
    assert len(server.deleted) == 1 and not server.vms


def test_a_vm_that_fails_to_start_is_deleted(server: StandInCove) -> None:
    server.new_vm_state = "failed"
    with pytest.raises(CoveError, match="failed to start"), cove_tools(cove=server.client()):
        pass
    assert len(server.deleted) == 1 and not server.vms


def test_a_vm_that_is_never_ready_is_deleted(server: StandInCove) -> None:
    server.new_vm_state = "starting"
    with (
        pytest.raises(CoveError, match=r"not ready after 0\.5 seconds"),
        cove_tools(cove=server.client(), ready_timeout_s=0.5),
    ):
        pass
    assert len(server.deleted) == 1 and not server.vms


def test_a_taken_name_is_changed(server: StandInCove) -> None:
    server.fail_next("POST", "/vms", 409, "vm_name_taken")
    with cove_tools(cove=server.client()):
        assert len(server.vms) == 1


def test_a_server_error_while_making_the_vm_cleans_up(server: StandInCove) -> None:
    server.fail_next("POST", "/vms", 500, "internal")
    with pytest.raises(CoveAPIError), cove_tools(cove=server.client()):
        pass
    assert [call.method for call in server.calls] == ["POST", "DELETE", "DELETE"]


def test_a_vm_that_appears_after_the_first_delete_is_deleted_too(
    server: StandInCove, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server may still be working on a create whose caller has gone."""
    monkeypatch.setattr(
        _vm, "_sleep", lambda _: server.add_vm(server.calls[-1].path.rpartition("/")[2])
    )
    server.fail_next("POST", "/vms", 502, "bad_gateway")
    with pytest.raises(CoveAPIError), cove_tools(cove=server.client()):
        pass
    assert not server.vms and len(server.deleted) == 1


def test_a_busy_server_is_waited_for(server: StandInCove, waits: list[float]) -> None:
    server.fail_next("POST", "/vms", 429, "rate_limited", retry_after="7")
    with cove_tools(cove=server.client()):
        pass
    assert waits[0] == 7


def test_a_failed_delete_is_a_warning_that_names_the_vm(
    server: StandInCove, caplog: pytest.LogCaptureFixture
) -> None:
    with cove_tools(cove=server.client()):
        (name,) = server.vms
        server.fail_next("DELETE", name, 500, "internal")
    assert name in caplog.text and "expiry" in caplog.text


def test_settings_come_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in ("COVE_API_URL", "COVE_API_KEY", "COVE_API_KEY_FILE"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(CoveConfigError, match="COVE_API_URL"), cove_tools():
        pass
    monkeypatch.setenv("COVE_API_URL", "https://cove.invalid")
    with pytest.raises(CoveConfigError, match="COVE_API_KEY"):
        _vm.client_from_env()
    key = tmp_path / "key"
    monkeypatch.setenv("COVE_API_KEY_FILE", str(key))
    with pytest.raises(CoveConfigError, match="cannot read"):
        _vm.client_from_env()
    for bad in ("made up", "made\nup", "made\x00up", "made-üp"):
        key.write_text(bad)
        with pytest.raises(CoveConfigError, match="cannot be in a key") as caught:
            _vm.client_from_env()
        assert "made" not in str(caught.value) + repr(caught.value.__cause__)
    key.write_text("not-a-real-key\n")
    _vm.client_from_env().close()
