"""A crew of one adds up a sales file inside a Cove VM.

A scripted model stands in for a real one, so no model key is needed and the run is always the
same. The tools are real: they make a VM, work in it, and delete it.

    python examples/sales_report.py          against a stand-in server, on your own machine
    python examples/sales_report.py --live   against the Cove server in COVE_API_URL
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any

# CrewAI's own settings, read when it is imported: no usage reports to its makers, no traces, and
# no question about uploading a trace the first time it runs in a terminal.
os.environ.update(
    CREWAI_DISABLE_TELEMETRY="true", CREWAI_TRACING_ENABLED="false", CREWAI_TESTING="true"
)

from crewai import Agent, Crew, Task
from crewai.llms.base_llm import BaseLLM
from crewai.tools import BaseTool
from stand_in import StandInCove

from runcove_crewai import cove_tools

ADD_UP = """
import csv
total = sum(int(row[1]) for row in csv.reader(open("sales.csv")))
print("Total:", total, file=open("report.txt", "w"))
"""
STEPS: list[tuple[str, dict[str, str]]] = [
    (
        "cove_files",
        {"action": "write", "path": "sales.csv", "content": "apples,10\npears,20\nplums,12\n"},
    ),
    ("cove_run_python", {"code": ADD_UP}),
    ("cove_run_command", {"command": "ls; cat report.txt"}),
]


class ScriptedModel(BaseLLM):
    """Asks for one tool call after another, and prints what each tool answered."""

    asked: int = 0

    def supports_function_calling(self) -> bool:
        return True

    def call(self, messages: Any, *_: Any, **__: Any) -> Any:
        if self.asked:
            answer = [m["content"] for m in messages if m["role"] == "tool"][-1]
            print("The tool answered:", answer.rstrip())
        if self.asked == len(STEPS):
            return "The total is 42. It is in report.txt."
        tool, arguments = STEPS[self.asked]
        self.asked += 1
        function = {"name": tool, "arguments": json.dumps(arguments)}
        return [{"id": f"call-{self.asked}", "type": "function", "function": function}]


def run(tools: list[BaseTool]) -> None:
    # For a real agent, name a model here instead, such as llm="openai/<model>".
    analyst = Agent(
        role="Analyst",
        goal="Answer with numbers you have worked out",
        backstory="Careful.",
        tools=tools,
        llm=ScriptedModel(model="scripted"),
    )
    task = Task(
        description="Save the sales figures in sales.csv and write their total to report.txt.",
        expected_output="The total",
        agent=analyst,
    )
    print("The agent said:", Crew(agents=[analyst], tasks=[task]).kickoff())


def main() -> None:
    parser = argparse.ArgumentParser(description="Add up a sales file in a Cove VM.")
    parser.add_argument("--live", action="store_true", help="use the server in COVE_API_URL")
    parser.add_argument("--image", help="the VM image (default: the server's)")
    parser.add_argument("--name-prefix", default="crew", help="what the VM's name starts with")
    args = parser.parse_args()
    logging.getLogger("crewai").setLevel(logging.ERROR)  # it warns that it cannot count tokens
    log = logging.getLogger("runcove_crewai")
    log.setLevel(logging.INFO)
    log.addHandler(logging.StreamHandler(sys.stdout))
    options: dict[str, Any] = {
        "image": args.image,
        "cpus": 2,
        "memory_mb": 2048,
        "max_lifetime_secs": 3600,
        "name_prefix": args.name_prefix,
    }
    if args.live:
        with cove_tools(**options) as tools:
            run(tools)
    else:
        with StandInCove() as server, cove_tools(**options, cove=server.client()) as tools:
            run(tools)


if __name__ == "__main__":
    main()
