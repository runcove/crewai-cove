# Changelog

All notable changes to `runcove-crewai`. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (before 1.0, a minor bump may break).

## [Unreleased]

## [0.1.0] - 2027-01-01

### Added

- **CrewAI agents can work in a Cove VM.** This package gives a crew three tools (run a command, run Python, read and write files) that share one VM, made when the crew starts and deleted when it ends; every VM also expires by itself. A VM that Cove paused is woken by the next tool call; when Cove refuses, the agent gets Cove's own reason within seconds. The README has an example that runs without a server.
