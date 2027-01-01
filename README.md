# Cove for CrewAI

Give [CrewAI](https://docs.crewai.com/) agents a Linux machine of their own to work in. The agent's commands, Python code
and files live in a Cove VM, made for the crew and deleted after it. Your computer is not touched.

**Only run code you trust in these VMs.** A VM can reach most of what the machine it runs on can reach, internal systems
included.

```python
from crewai import Agent, Crew, Task
from runcove_crewai import cove_tools

with cove_tools(cpus=2) as tools:
    engineer = Agent(
        role="Engineer",
        goal="Solve the task by writing and running code",
        backstory="You check your work.",
        tools=tools,
    )
    task = Task(
        description="Write a small Python script and run it.",
        expected_output="What the script printed",
        agent=engineer,
    )
    print(Crew(agents=[engineer], tasks=[task]).kickoff())
```

Once a version is on the [releases page](https://github.com/runcove/crewai-cove/releases), `pip install runcove-crewai` installs it.
Until then the package is not on PyPI: install it from a clone, as below. The example needs a clone too.

## Try it

This works on Linux and on Macs with Apple silicon (**macOS 15 or newer**). You need Git and **Python 3.11, 3.12 or 3.13**.
CrewAI does not run on 3.14 or newer yet. If you have none of the three, get one from
[python.org](https://www.python.org/downloads/) or, on a Mac, with `brew install python@3.13`.

**1. Install.** From a clone of [the repository](https://github.com/runcove/crewai-cove), in this README's
folder, with the version you have in place of `3.13`:

```sh
python3.13 -m venv .venv
.venv/bin/pip install --require-hashes --only-binary :all: --no-deps -r requirements-dev.lock
.venv/bin/pip install --no-deps --no-build-isolation .
```

CrewAI brings about a hundred packages (800 MB), so this takes a few minutes. The last line of output must start with
`Successfully installed`; pip may add a notice about a newer pip after it.

**2. Run the example on your own machine.** It needs no Cove server, no key and no model:

```sh
.venv/bin/python examples/sales_report.py
```

You should see exactly this, except that the ten characters after `crew-` differ each time:

```text
Created Cove VM crew-3f9c0a71be
The tool answered: Wrote /workspace/sales.csv.
The tool answered: Exit code 0. No output.
The tool answered: Exit code 0.
report.txt
sales.csv
Total: 42
The agent said: The total is 42. It is in report.txt.
Asked Cove to delete VM crew-3f9c0a71be
```

A small stand-in for a Cove server made that output, so no VM was involved. The tools and the commands were real; the
commands ran in a temporary folder on your machine.

**3. Run it in a real VM.** You need two things from a Cove server:

- **The address of its API.** It is not the address of the web app. Ask whoever runs the server.
- **A key** with five permissions: `vms:read`, `vms:write`, `vms:exec`, `files:read` and `files:write`. A key made with
  Cove's defaults has them. With the `cove` command signed in to that server, this puts one that lasts 90 days in a file
  that only you can read:

  ```sh
  cove login --reauth
  (umask 077; cove --no-json key create --label my-agent --quiet > "$HOME/.cove-agent-key")
  ```

  The first line asks you to confirm in the browser. Without it, Cove may ask in the middle of the second, and its question
  would end up in the file.

Then:

```sh
export COVE_API_URL="https://<cove-host>"
export COVE_API_KEY_FILE="$HOME/.cove-agent-key"
.venv/bin/python examples/sales_report.py --live
```

If your server's certificate comes from a private authority, also point `SSL_CERT_FILE` at that authority's certificate.
Python does not use the ones in the macOS keychain.

The output is the same. If the server is older or newer than the Cove SDK, you also see a `CoveApiVersionWarning`, which
is harmless.
Making the VM can take a minute or more. The example deletes it at the end, and Cove deletes it after an hour if the
example could not.

The model in this example is scripted, so it always gives the same answers and costs nothing. To use a real one, build
your crew as at the top of this page and give the agent a model as CrewAI's own guide says.

CrewAI reports usage to its makers, and the first time it runs in a terminal it asks whether to upload a trace. The
example turns both off. In your own program that choice is yours: see `CREWAI_DISABLE_TELEMETRY` and
`CREWAI_TRACING_ENABLED` in CrewAI's documentation.

## The tools

| Tool | What the agent can do |
|---|---|
| `cove_run_command` | Run a shell command, as root, and get its exit code and output |
| `cove_run_python` | Run a Python 3 program and get its exit code and output |
| `cove_files` | Read, write or list files |

All three work on the same VM, so a file one of them writes is there for the others and for the next call. To give an
agent fewer, pick them by name: `[tool for tool in tools if tool.name != "cove_files"]`. Agents that share the tools
share the VM; for a VM each, open one `cove_tools` block per agent.

## Settings

| Variable | Meaning |
|---|---|
| `COVE_API_URL` | The address of the Cove API, starting with `https://` |
| `COVE_API_KEY` | A Cove API key |
| `COVE_API_KEY_FILE` | Instead: a file holding the key |

You can also build the connection yourself, and close it yourself: `cove_tools(cove=CoveClient(url, token=key))`.

| Option | Default | Meaning |
|---|---|---|
| `vm` | none | Use this VM of yours instead of making one. It must not be stopped |
| `image`, `cpus`, `memory_mb`, `disk_size_gb` | the server's | The machine to make |
| `team` | none | Charge the VM to a team's quota |
| `max_lifetime_secs` | 14400 (4 hours) | Cove deletes the VM this long after making it. At least 3600 |
| `name_prefix` | `crew` | What the VM's name starts with |
| `ready_timeout_s` | 300 | How long to wait for a VM to be ready |
| `workspace` | `/workspace` | The folder commands start in; made if it is missing |
| `env` | none | Variables set for every command. The agent can read them |

The image needs `sh`, the usual small Unix commands, and `python3` for `cove_run_python`.

## Who makes and deletes the VM

- **The `with` block makes one VM** and deletes it at the end, also when the crew fails or you press Ctrl-C.
- **If your program is killed,** nothing is left to delete the VM. Cove does it when `max_lifetime_secs` is up.
- **An idle VM is paused by Cove,** after 30 minutes by default. The next tool call wakes it, and goes on where it was.
  A VM that you stop yourself stays stopped.
- **If a delete fails,** a warning in the log names the VM, and your crew's result still reaches you.
- **Your own VM,** given as `cove_tools("my-vm")`, is never stopped or deleted. The agent is root in it and can change
  anything there.

## What the agent is told

- **A command that fails** gives its exit code and output. It is not an error of the tool.
- **When Cove cannot do something,** the agent gets a CrewAI tool failure with the reason, and can go on.
- **Commands stop after 300 seconds** unless the agent asks for more, up to a day.
- **Output over 20,000 characters** loses its middle, and a longer file is cut at 20,000 bytes. The agent is told.
- **If contact with a command is lost,** the agent gets the output so far and is told that the command may have run. The
  tools never send it twice.
- **A command that a signal ends** has exit code -1. Cove does not say which signal.
- **Calls in one message run in order,** one after the other. CrewAI would run them side by side, and then "run a.py" could
  come before "write a.py". For that the tools set CrewAI's `max_usage_count` to a number no crew reaches; do not remove it.
- **A repeated command runs again.** CrewAI normally answers a repeated call from memory; these tools turn that off.

## What it cannot do

- **Typing into a running command,** and terminal programs. Cove has no such call.
- **Reading files that are not text.** The agent can still work on them with commands.
- **`cove_files` refuses `~` in front of a path**, because only a command knows it.

## Development

```sh
.venv/bin/ruff format --check . && .venv/bin/ruff check . && .venv/bin/mypy
.venv/bin/pytest
```

From the top of the Cove repository, `scripts/test-integration-crewai.sh` does the same from a clean install.

The tests use the stand-in server in `examples/stand_in.py`: real commands and files in a temporary folder, no network,
no key. They show how the tools behave against the API as documented, not that a given server behaves that way; for that,
run `tests/live_check.py`, with the same settings as the example.
