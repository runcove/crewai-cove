"""Who makes the VM, who deletes it, and what happens when something goes wrong."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from cove_sdk import CoveAPIError, CoveConfigError, CoveError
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
