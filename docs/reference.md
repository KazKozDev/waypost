# Reference

Endpoints, commands, the swarm, background jobs and metrics.

## API extensions

On top of the OpenAI spec (not forwarded to providers):

| Field | Meaning |
|---|---|
| `privacy: "strict"` | forbid providers that train on data, also when `model` names one |
| `latency_class: "batch"` | speed does not matter, save the quota; hedging is off |
| `session_id` | sticky routing: do not lose the warmed prefix |
| `no_cache` | bypass the cache |
| `idempotency_key` | a retry after a network drop does not charge the quota twice (also via the `Idempotency-Key` header) |

The response contains a `router` block with the decision diagnostics:
provider, model, key index, tier, the fallback path, the attempt count,
cache status, the hedging and escalation facts. Without it, routing
debugging turns into guesswork.

## Endpoints

| Method | Path | Why |
|---|---|---|
| POST | `/v1/chat/completions` | the main one, including SSE streaming |
| POST | `/v1/responses` | Responses API compatibility, function calls and SSE streaming |
| POST | `/v1/embeddings` | local embeddings, 25 ms microbatching |
| POST | `/v1/rerank` | RAG chunk selection with a cross-encoder |
| POST | `/v1/batches` | an offline job (inline or JSONL) |
| GET | `/v1/batches[/{id}[/output]]` | status and results |
| POST | `/v1/batches/{id}/cancel` | cancel |
| GET | `/v1/models` | what is available, with the data policy |
| GET | `/v1/stats` | quotas, cache, cascade, hedges, jobs |
| GET | `/v1/discovery` | what auto-discovery found |
| GET | `/v1/pricing` | paid or free, and how it is proven |
| GET/POST | `/v1/jobs`, `/v1/jobs/{name}/run` | control plane |
| GET | `/v1/capacity` | how many models could take a request of this size now |
| POST | `/v1/chat/search` | chat with web search, as an SSE stream |
| GET | `/v1/search/status` | whether web search is configured and running |
| GET/POST | `/v1/swarm/runs[/{id}[/events]]` | start, list and follow swarm runs |
| POST | `/v1/swarm/runs/{id}/messages`, `/pause`, `/interrupt`, `/resume` | steer a run |
| POST | `/v1/feedback` | rate an answer, which feeds the bandit |
| GET | `/metrics` | Prometheus |
| GET | `/health` | breakers |

## Commands

```bash
waypost                       # start the server
waypost keys                  # interactively enter all keys
waypost keys list             # which keys are set (masked, with source)
waypost keys keychain --purge # move keys from .env to macOS Keychain
waypost models                # models from the manifest
waypost discover              # auto-discovery of free models
waypost probe                 # probing (TTFT, limits, capability)
waypost stats                 # stats of the running server
waypost jobs [--run probe]    # control-plane background jobs
waypost batch submit job.jsonl
waypost batch status batch_…  # and output / cancel / list
waypost report                # telemetry report (--json/--csv)
waypost train-head --data …   # train the L1 classifier head
```

## Autonomous agent swarm (optional)

The default engine uses a shared task board: agents execute ready tasks,
split compound work and integrate their results. Independent checkers accept
results; failed or unavailable checks produce a **partial** result, never a
successful learning signal. Checkpoints preserve both work and verification.
The older coordinator and pipeline engines remain available.
Defaults bound a run to 200 LLM calls, 40 actions per agent attempt, 64 tasks
and 1,800 seconds. Explicit configuration can override these limits.

* **Native tool calls.** Agents call their tools (files, Python, web search,
  page reads) through the model's own tool-call API. Long pages are read as
  relevant excerpts.
* **Shared claims.** Agents publish evidence-backed claims to one ledger that
  every agent reads. A claim's quote is checked against the stored source.
* **Roles, not models.** Each kind of work asks the router for a task class,
  a tier and a thinking budget, never for a named model. The bandit learns
  per `class@role`, and checkers' verdicts are sent to `/v1/feedback`.
* **Capacity-driven.** A run starts as many agents as `GET /v1/capacity` says
  models can take right now.
* **Research as cells.** If a request asks for values of a known indicator
  (inflation, GDP growth, unemployment) from known publishers (Banco de
  España, ECB, European Commission, IMF, INE), code breaks it into cells:
  indicator × entity × period × kind × publisher. A cell that no publisher
  covers is marked infeasible before any agent starts. Code fetches the
  documents and stores them whole, cut into spans. A model only picks the
  span that holds each value, or says it is absent, and the answer quotes
  those spans verbatim. Other requests use the task board. The design is in
  [docs/swarm-target-architecture.md](swarm-target-architecture.md).

The **Рой** tab after Chat lets you start a task, read the live agent journal,
send corrections, pause, interrupt and resume a run. Runs stop when the app
closes and resume when it opens.

```bash
pip install -e '.[swarm]'
waypost-swarm run --task 'Design and document a CSV reconciliation library' --run-dir var/swarm/example
waypost-swarm status var/swarm/example
waypost-swarm resume var/swarm/example
```

Start Waypost first. All inference goes through `http://127.0.0.1:8080/v1`
with `model=auto`. See [the swarm guide](swarm.md) for topology, inputs,
Python execution, progress checks and recovery.

## Web search (optional)

The chat and the swarm can search the web through an MCP search server
(for example footnote-mcp) that runs over stdio. Waypost keeps one
long-lived server process and offers models only three of its tools:
`web_search`, `web_search_recent` and `web_read`. `web_read` opens only
public URLs.

```bash
ROUTER_SEARCH_MCP_COMMAND=footnote-mcp   # empty: no search
ROUTER_SEARCH_MAX_CALLS=3                # searches per chat answer
```

`/v1/chat/completions` stays a transparent proxy and never calls a tool.
Search runs only in `/v1/chat/search` (the chat's search toggle) and in the
swarm. Without the setting, the toggle says search is not configured and
the swarm falls back to its built-in `web_search`.

## Control plane

Background jobs independent of each other (a failed one does not bother
its neighbors):

| Job | By default | What it does |
|---|---|---|
| `discovery` | every 12 h | looks for new free models at providers |
| `probe` | every 24 h | measures TTFT, limits, working capabilities |
| `health` | every 5 min | pulls measured reliability into the registry |
| `purge` | every 6 h | cleans expired idempotency records |

`probe` spends quota. Turn it off with `ROUTER_ENABLE_PROBE=false` and run
it by hand with `waypost probe --apply`. A
measurement always overrides the manifest: documentation lies more often
than `x-ratelimit-*` headers.

## Observability

```bash
curl localhost:8080/v1/stats     # quotas, cache, cascade, hedges, jobs
curl localhost:8080/metrics      # Prometheus
waypost report --days 7          # telemetry report
```

Metrics: `waypost_requests_total`, `waypost_latency_ms` (a histogram
per provider), `waypost_quota_remaining`, `waypost_breaker_state`,
`waypost_cache_hit_rate`, `waypost_escalations_total`,
`waypost_hedges_total`, `waypost_guard_total`, `waypost_tokens_total`,
`waypost_latency_ema_ms` and `waypost_latency_drift_ratio` (a ratio above
~2.5 is a provider degrading while still answering 200),
`waypost_learned_rpm`, `waypost_inflight`, `waypost_pool_size` by
lifecycle state, `waypost_feedback_total` by signal kind. `/v1/stats` also carries `registry_version` and whether
state is shared or in-process.

The terminal logs say what happened:

```
ROUTE groq/llama-3.3-70b task=code tier=L src=rules attempts=1 path=groq/… → groq 780ms
CACHE exact hit task=chat tier=S
VERIFY fail reason=language_mismatch → escalate
HEDGE openrouter/… silent > 1.5s → in parallel groq/…
GUARD override in untrusted block → fence
attempt groq/…[key0] failed: [Verdict.SWITCH] 429: rate limit
```

## Efficiency

**Embedding microbatching.** A 25 ms window glues single calls into one
encoder pass. For chat, batching is a TTFT loss; for embeddings the
opposite: they come in batches, and the latency of one vector matters to
no one. The average batch size is visible in
`/v1/stats → embeddings.avg_batch`.

**Batch API.** An offline job with a window up to 24 h runs in the
background with `latency_class=batch`, bounded parallelism and an item
returned to the queue if it hit a quota. State is in SQLite — a job of
ten thousand requests survives a restart.

**Reranking over compression.** Sending 5 of 20 found chunks is usually
better than compressing all 20: `/v1/rerank`.

**Context compression** (`ROUTER_COMPRESS_MODE`) is off by default on
purpose: it breaks the prefix cache, drops accuracy on code and
structures, and only pays off above a length threshold. The `safe` mode
is a deterministic cleanup of duplicates and whitespace in the dynamic
zone; `llmlingua` is LLMLingua-2. The system prompt and tool
descriptions are never touched.

**The local model parallelism cap** (`concurrency: 1` in the manifest)
is not tuning: mlx-lm holds weights in shared memory, and two heavy
generations at once contend for memory, not speed.

## More than one replica

By default a second instance is refused: `InstanceLock` exists because
two processes each tracking "20 of 30 rpm used" will happily send 40.
That is an honest default for a single node, but it is a wall rather than
an answer.

```bash
pip install -e ".[cluster]"
export ROUTER_REDIS_URL=redis://localhost:6379/0
```

With that set, the three counters that only mean anything if every
replica agrees on them — the quota ledger, the circuit breaker, the
learned rate limits — move to Redis, and the instance lock steps aside.
Every mutation is a single server-side Lua script, so "check the
remaining quota and take a slot" cannot interleave between replicas, and
the breaker threshold is counted once for the cluster instead of once per
replica. Everything else (bandit posteriors, latency EMAs, the registry)
stays per-replica: it converges, and disagreement costs a little routing
quality rather than a burst of 429s.

If Redis goes away the router keeps serving from its local counters and
says so in the log. A quota counter that cannot be read is a reason to be
slightly over budget, never a reason to stop.

## Training on your own logs

```bash
ROUTER_ENABLE_PROMPT_LOG=true python -m waypost.server   # accumulate traffic
python -m scripts.cluster_logs --clusters 8              # what it consists of
python -m scripts.reward_score --sample 50 --apply       # a dense task×model matrix
python -m scripts.train_head --data var/labels.jsonl     # the L1 head
ROUTER_ENABLE_L1_CLASSIFIER=true python -m waypost.server
```

`cluster_logs` shows the empirical task classes instead of ones invented
in advance, and doubles as a drift detector. A cluster where the rules
give one class but escalations are many is the first candidate for
relabeling.

`reward_score` runs the accumulated requests through several models and
compares the answers with a judge (a local model by default — free and
private), giving the bandit a dense matrix instead of sparse online
signals.

## Manual test: interactive chat

```bash
python -m scripts.chat                 # normal mode
python -m scripts.chat --stream
```

After each answer it shows the router's decision. In-chat: `/model
NAME`, `/privacy strict`, `/temp 0.7`, `/stream on|off`, `/clear`,
`/quit`.

## Installing extras

```bash
pip install -e ".[ml]"        # real embeddings (model2vec)
pip install -e ".[rerank]"    # the bge-reranker-v2-m3 cross-encoder
pip install -e ".[analysis]"  # HDBSCAN for log clustering
pip install -e ".[compress]"  # LLMLingua-2
```

Everything is optional. Without `[ml]` embeddings are computed by the
lexical fallback — honestly visible in `/v1/stats → embeddings.backend`,
and you cannot tune the semantic-cache threshold against it.

## Tests

```bash
python -m pytest -q
```

None of them hits the network: upstreams are replaced with
`httpx.MockTransport`. What is checked is behavior, not line coverage —
a 429 switches without a retry, a 5xx retries twice and switches, a 400
fails at once, key exhaustion moves to the second key of the same
provider, `privacy: strict` does not touch the cloud under any scoring,
a canceled hedge returns the quota, the local model does not run two
generations at once, planning does not consume the breaker's half-open
probe token, a 429 does not open the breaker while a 5xx does, the ladder
respects its deadline and still reaches the local fallback, a model is
quarantined only after two dead probes and can come back from it, a
reload that would break an invariant is refused outright, a reload that
passes but routes worse rolls itself back. The cluster tests run against
a real Redis and skip without one — a distributed counter tested only
against a mock is one whose whole reason for existing, what happens when
two writers race, was never tested.
