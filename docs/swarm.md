# Waypost Swarm

A local autonomous task engine built with **Swarms 15.0.3** agents. Every
agent uses a custom LLM adapter pointed at Waypost. Provider selection,
free-tier quotas, retries and local fallback remain Waypost's responsibility.
This is an optional module; installing/running the router does not start a swarm.

## Topology

The default `swarm` engine coordinates through a task board. An agent can
execute, split a compound task immediately, or identify a conflict. Only
accepted dependencies unlock consumers. A parent may inspect unsuccessful
children and attempt a repair, but the final result still requires review.

Checkers use tools and link research, numerical and code conclusions to
actual observations. A code check uses `run_artifact` to execute a named file
inside the OS sandbox and records its content hash. A successful unrelated
Python command is not a build verification. Source checks must open every
cited URL and quote evidence from successful fetches. Semantic support and
coverage remain model judgments; this is not a mathematical proof of truth.

`done` means accepted. Unavailable or rejected verification yields `partial`;
missing or unsuccessful required dependencies yield `blocked`. A run is
`completed` only when its goal was accepted. Partial work remains available
in the UI and result file without receiving a positive learning signal.

The previous `coordinator` and `pipeline` engines are still available for
existing checkpoints and comparisons. Their legacy phase behavior is unchanged.
Swarms supplies Agent execution; Waypost owns scheduling, tools, verification,
checkpointing and budgets. No hosted Swarms service or API key is required.

## Install and run

Python 3.11+ on macOS/Linux. In the Waypost repository:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[swarm]'
```

Start the configured Waypost server in one terminal:

```bash
python -m waypost.server
```

In another terminal using the same environment:

```bash
waypost-swarm run \
  --task 'Design a Python library for invoice validation. Write the implementation, tests, and usage guide. Review the result against explicit acceptance criteria.' \
  --run-dir var/swarm/invoice-library
```

Use `python -m waypost.swarm` if the console script is not on PATH.
Waypost must have at least one working upstream or local model. An installed
router alone does not supply inference.

The Waypost UI has a **Рой** tab immediately after Chat. Enter a task there,
follow the live agent journal, send corrections as messages, pause, interrupt,
and resume a saved run. A correction replans from the latest checkpoint; an
interrupted run also resumes from its checkpoint. UI runs are stored beside the
router database in `swarm-ui/`. The server environment needs the optional
`swarm` dependencies installed.

For numerical/data tasks, supply files and optionally allow Python:

```bash
waypost-swarm run \
  --task 'Analyze sales.csv, check totals and missing values, write a report with reproducible calculations and a CSV of results.' \
  --input sales.csv \
  --run-dir var/swarm/sales-analysis
```

Python and public internet tools are enabled by default; use `--no-python`
or `--no-network` to disable them. Python requires macOS Seatbelt and fails
closed if the OS sandbox cannot start. The checker cannot write deliverables.
Each agent has its own output and scratch directories and a shared package
library. Network access remains an explicit capability of the run.

### Configuration

```bash
waypost-swarm run --task-file task.txt \
  --base-url http://127.0.0.1:8080/v1 \
  --model auto --privacy strict --concurrency 1 \
  --max-tokens 1536 \
  --request-timeout 310
```

Defaults: 64 tasks, 40 actions per agent attempt, 200 LLM calls, and
1,800 seconds per run. `max_rounds` remains unset for legacy engines. CLI
`--max-tasks`, `--max-steps`, `--max-calls`, and `--max-seconds` override defaults;
the Python API also accepts explicit `None` for an unlimited budget. Old
checkpoints retain their saved limits. These are execution limits, not a
measured dollar budget, and the wall-time limit is cooperative.

- `WAYPOST_BASE_URL` sets the CLI default endpoint.
- `WAYPOST_API_KEY` is optional, for a protected router deployment; the default
  value is `unused`. Keys are never written into configuration checkpoints.
- `privacy strict` delegates local-only routing to Waypost. Otherwise the router
  applies its normal policy, including automatic PII detection.
- `concurrency 1` is useful when the local model is the main source of inference.
- Every request uses `latency_class=batch`, `no_cache=true`, a role-specific
  session ID, JSON output mode and a unique idempotency key.
- `max_calls` counts requests to Waypost, including invalid-output correction
  attempts. It does not count internal provider retries or measure dollar cost.
- `max_tokens` caps requested output tokens per call, not total prompt tokens
  (default 1536). The router reserves prompt + `max_tokens` against a provider's
  tokens-per-minute limit, so a large value excludes small-TPM providers such as
  Groq. A cut-off answer is retried once with twice the room.
- Time is checked between steps and used to bound HTTP/tool timeouts. It is a
  cooperative budget, not a hard process-kill deadline; an in-flight HTTP call
  can exceed the remaining wall time. Elapsed time and call counts persist on resume.

## Outputs and recovery

Each run directory contains:

| Path | Contents |
|---|---|
| `state.json` | Atomic checkpoint: graph, completed work, observations, counters, reviews |
| `events.jsonl` | Tool actions/results and router diagnostics/usage |
| `result.md` | Latest synthesized deliverable, including a partial draft on review failure |
| `workspace/inputs/` | Copies of supplied files |
| `workspace/artifacts/r1/<task>/` | Per-specialist output files; later rounds use r2, r3, etc. |

```bash
waypost-swarm status var/swarm/sales-analysis
waypost-swarm resume var/swarm/sales-analysis
```

Resume uses the saved settings and skips completed tasks. A run lock prevents
two processes from resuming the same run concurrently. Failed HTTP calls can be
retried through resume; execution budgets are not reset.

If a process stops during a tool call, the checkpoint marks its outcome unknown.
Inspect artifacts and the journal before continuing:

```bash
waypost-swarm resume var/swarm/sales-analysis --acknowledge-interrupted-tools
```

This records an unknown outcome and asks the agent to inspect before repeating
work. It does **not** guarantee exactly-once external effects.

`completed` means the model reviewer accepted the result. In the default swarm,
`partial` means some work was returned but the goal was not accepted; the
assessment records rejected, unavailable verification, or blocked dependencies. `needs_attention`
means the progress checks need user guidance (or an explicitly configured round
limit was reached); `budget_exhausted` means an optional call/step/time limit
was hit. `failed`, `interrupted`, and `needs_attention` runs can be resumed,
and a correction can reopen a completed run in the UI. CLI exit code
is 0 for completed runs and 2 otherwise; `status` itself exits 0.

Check the status alongside `result.md`: a draft file alone is not a success flag.
The journal and checkpoints contain task/file contents; keep the run directory private.

## Current scope

- Autonomous planning, local document/code generation, supplied-file analysis,
  synthesis and iterative review.
- Public web search and page fetching are available. Search uses DuckDuckGo
  HTML with a best-effort Bing RSS fallback; upstream format changes or blocks
  are reported explicitly, not treated as an empty successful search. No full
  browser, email, deployment, MCP or distributed workers are built in.
- Shared per-run web cache: live 2 minutes, news 15 minutes, reference 1 hour,
  stable 24 hours. Tools accept `freshness` (cache lifetime only; search
  results are never filtered by date) and `refresh`. Origin no-store,
  no-cache and private directives prevent caching; max-age can shorten TTL.
  A failed forced refresh removes the old entry. Fetch dates, publisher dates,
  metadata conflicts and content hashes are separate fields. An unchanged or
  recently fetched page does not prove the underlying news is current.
- Research and decision task answers are not memoized. Other accepted,
  independent work can be reused within the same turn and parent only while
  inputs, requirements and artifact hashes match (maximum 24 hours). Dependent
  work and transient dead ends are not memoized.
- Review is LLM-based and can be wrong. This is a runnable initial engine, not a
  guarantee that arbitrary complex tasks will be solved correctly.
- Text inputs only; file reads are bounded to 2 MB, with 20,000-character pages.
  Board summaries are bounded; `read_task_result` retrieves full task answers,
  and `read_observation` retrieves earlier tool evidence. A working summary and
  evidence index persist outside the recent-history window. Very large tasks should
  be split or use explicit artifacts to avoid context-window overflow.
- Python dependencies/tools are those installed in the active environment.

## Python API

```python
from waypost.swarm import SwarmConfig, SwarmEngine

engine = SwarmEngine("var/swarm/example", SwarmConfig(concurrency=2))
state = engine.run("Create a documented implementation of a CSV reconciliation tool")
print(state["status"], state.get("draft"))
```

## Verification

```bash
pip install -e '.[dev,swarm]'
python -m pytest tests/test_stigmergy.py tests/test_swarm_hardening.py tests/test_swarm.py -q
python -m pytest -q
```

The suite exercises DAG validation/dependencies/concurrency, file tools, Python
timeouts, repair, budget stops, failure recovery, and a real Swarms `Agent` with
a mocked Waypost HTTP response. It spends no provider quota. Live model quality
requires a running, configured Waypost instance and representative user tasks.
