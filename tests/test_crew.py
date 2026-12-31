"""Whole crews: CrewAI calls the tools the way it does for a real model."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from conftest import NO_WAKE
from crewai import Agent, Crew, Task
from crewai.llms.base_llm import BaseLLM
from pydantic import Field
from stand_in import StandInCove

from runcove_crewai import _vm, cove_tools

APPEND = {"command": "echo again >> log; wc -l < log"}


class Model(BaseLLM):
    """Calls cove_run_command with each step in turn, then finishes."""

    steps: list[Any]
    """Arguments for one call, or a list of them for several calls in one message."""
    native: bool = True
    seen: list[str] = Field(default_factory=list)

    def supports_function_calling(self) -> bool:
        return self.native

    def call(self, messages: Any, *_: Any, **__: Any) -> Any:
        self.seen.append(json.dumps(messages, default=str))
        if not self.steps:
            finish = "Thought: I now know the final answer\nFinal Answer: "
            return "done" if self.native else f"{finish}done"
        step = self.steps.pop(0)
        if isinstance(step, list):
            return [_call(json.dumps(each), f"{len(self.seen)}-{n}") for n, each in enumerate(step)]
        arguments = json.dumps(step)
        if not self.native:
            return f"Action: cove_run_command\nAction Input: {arguments}"
        return [_call(arguments, str(len(self.seen)))]

    async def acall(self, messages: Any, *_: Any, **__: Any) -> Any:
        return self.call(messages)


def _call(arguments: str, number: str) -> dict[str, Any]:
    function = {"name": "cove_run_command", "arguments": arguments}
    return {"id": f"call-{number}", "type": "function", "function": function}


def crew(server: StandInCove, model: Model, *, in_async: bool = False) -> str:
    with cove_tools(cove=server.client()) as tools:
        agent = Agent(role="Engineer", goal="Work", backstory="Careful.", tools=tools, llm=model)
        task = Task(description="Count.", expected_output="A number", agent=agent)
        team = Crew(agents=[agent], tasks=[task])
        return str(asyncio.run(team.akickoff()) if in_async else team.kickoff())


def test_a_model_that_calls_tools_natively(server: StandInCove) -> None:
    model = Model(model="scripted", steps=[APPEND])
    assert crew(server, model) == "done"
    assert "Exit code 0." in model.seen[-1]
    assert not server.vms


def test_calls_in_one_message_run_in_their_order(server: StandInCove) -> None:
    both = [{"command": "sleep 0.5; echo written > n"}, {"command": "cat n"}]
    model = Model(model="scripted", steps=[both])
    assert crew(server, model) == "done"
    assert "Exit code 0.\\nwritten" in model.seen[-1]


def test_an_async_crew(server: StandInCove) -> None:
    model = Model(model="scripted", steps=[APPEND])
    assert crew(server, model, in_async=True) == "done"
    assert "Exit code 0." in model.seen[-1]


def test_the_model_is_told_in_coves_words_why_the_vm_cannot_be_woken(
    server: StandInCove, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_vm, "_WAKE_TIMEOUT_S", 1.0)
    model = Model(model="scripted", steps=[APPEND])
    with cove_tools(cove=server.client()) as tools:
        for vm in server.vms.values():
            vm.state, vm.no_wake = "hibernated", NO_WAKE
        agent = Agent(role="Engineer", goal="Work", backstory="Careful.", tools=tools, llm=model)
        task = Task(description="Count.", expected_output="A number", agent=agent)
        assert str(Crew(agents=[agent], tasks=[task]).kickoff()) == "done"
    assert NO_WAKE in model.seen[-1]


def test_the_same_command_twice_runs_twice(server: StandInCove) -> None:
    for native in (True, False):
        model = Model(model="scripted", steps=[APPEND, {"command": "true"}, APPEND], native=native)
        assert crew(server, model) == "done"
        ran = [call["command"][-1] for call in server.execs()]
        assert ran.count(APPEND["command"]) == 2
        server.calls.clear()


def test_a_failed_command_is_sent_once_and_the_model_hears_why(server: StandInCove) -> None:
    for native in (True, False):
        model = Model(model="scripted", steps=[APPEND], native=native)
        with cove_tools(cove=server.client()) as tools:
            agent = Agent(role="E", goal="Work", backstory="Careful.", tools=tools, llm=model)
            task = Task(description="Count.", expected_output="A number", agent=agent)
            server.fail_next("POST", "/exec", 503, "unavailable")
            Crew(agents=[agent], tasks=[task]).kickoff()
        ran = [call["command"][-1] for call in server.execs()]
        assert ran.count(APPEND["command"]) == 1
        assert "may have run" in model.seen[-1]
        server.calls.clear()
