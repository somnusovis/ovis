# OVIS current direction (user correction, 2026-09-28)

- Primary objective: basic electronic life and observable heritable evolution in an electronic substrate. Do not assume carbon-based advanced-life traits, a mandatory Shared Brain, or obtaining root as the goal.
- User requires TUI / SSH operation on the existing resource-limited VM. Do not add a browser UI, HTTP dashboard, desktop GUI or heavy TUI framework to the experiment.
- Current main mode is `simulation/electronic/`; read `docs/electronic-life.md` and `docs/electronic-vm.md`. Legacy `life/`, LDM, checkpoints and experiments remain reproducible historical baselines. Old locked goals do not override the user's correction.
- Target VM record: Ubuntu 22.04.5, 2 vCPU, 7.7 GiB RAM, 78 GB disk, Python 3.10.12, interpreter `~/venvs/ovis/bin/python`. Recorded SSH target `<vm-user>@<vm-host>`; confirm connectivity and actual resources before claiming VM validation.
- Deliver a persistent world with visible program/ancestry evidence, pause/resume/export and measured resources. Do not call an accelerated diagnostic run the completed ongoing experiment.
- Explicitly distinguish engineered seed/rules, observed variation, demonstrated inheritance, adaptation evidence, and open-ended evolution. Logical credits/memory are not per-organism OS resource allocations.
- Keep `life/` frozen; use its SHA256 verifier. Run the six-package regression when shared files change. On this Windows host use `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8` so legacy subprocess tests decode Chinese output consistently.
- No subagent delegation is authorized by this file.
