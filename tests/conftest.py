from __future__ import annotations

import os
from collections.abc import Iterator

# Before CrewAI is imported: nothing is reported, traced or asked.
os.environ.update(
    CREWAI_DISABLE_TELEMETRY="true", CREWAI_TRACING_ENABLED="false", CREWAI_TESTING="true"
)

import pytest
from crewai.tools import BaseTool
from stand_in import StandInCove

from runcove_crewai import _vm, cove_tools

NO_WAKE = (
    "the VM's maximum lifetime is over, so Cove would delete it, with its disk, within about a "
    "minute of waking it. To keep it, first run "
    "`cove expiry mine set --max-lifetime <duration, or never>`"
)
"""What Cove says of a hibernated VM that it will not wake."""


@pytest.fixture
def server() -> Iterator[StandInCove]:
    with StandInCove() as server:
        yield server


@pytest.fixture
def tools(server: StandInCove) -> Iterator[dict[str, BaseTool]]:
    with cove_tools(cove=server.client(), env={"GREETING": "hi there"}) as tools:
        yield {tool.name: tool for tool in tools}


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The adapter's waits, in seconds, taken without waiting."""
    taken: list[float] = []
    monkeypatch.setattr(_vm, "_sleep", taken.append)
    return taken
