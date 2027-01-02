# How routing works

How Waypost picks a model, what it does when one fails, and how it learns.

## In short

```text
request → privacy check → cache → pick a model → send → check the answer → reply
                                       ↑           │            │
                                       └── next key, provider or model
```

1. Models that cannot take the request are removed: no quota, no tool support, wrong data policy.
2. The rest are ranked by quality on this kind of task, speed, remaining quota and reliability.
3. After a refusal, a timeout or a broken answer, the next candidate gets the request, within one time limit.
4. Checks and your ratings change the ranking for later requests.

## How decisions are made

**Policy is a filter, not a score.** A score can be outweighed: a
low-quality model wins if the others are busy. A rule cannot be
outweighed — a request with detected PII never goes to a provider
marked as training on data, even when you name its model.

**Filter and scoring are separate.** If capability is weighed, a model
without tool calling gets a high speed score and breaks the request.

**Error asymmetry.** Underestimating complexity costs more than
overestimating it: the first costs an escalation and double quota spend.
So low classifier confidence raises the tier rather than lowering it.

**Scoring:**

```
score = w_q · quality(task, model)      # bandit over the manifest
      − w_l · normalize(ttft)
      − w_b · share of the daily quota
      + w_c · affinity to a warmed prefix
      + w_r · measured reliability
```

Weights depend on `latency_class`: interactive cares about TTFT, the
background about saving the quota that interactive will need.

Quality combines the manifest, the task/model bandit, then the query
predictor and similar attempts, in that order. Contextual evidence is
weighted by its support; it is no longer discarded when the bandit has
observations. Each contextual layer retains at least 10% of the broader
estimate, including its exploration.

Delivery and quality are separate signals. Completing a stream does not
train quality without content verification. Passing JSON, tool-argument or
Python syntax checks contributes only 0.25 observations; unchecked prose
contributes none. Each completed attempt teaches its own offering, so a
successful escalation does not punish the model that rescued the request.
Explicit user ratings take precedence over inferred reactions and weak
checks in training; implicit feedback has weight 0.25. The training set
omits unknown outcomes and old generic passes marked `weak`. Existing
bandit state and predictor files are retained; historical bias in those
artifacts is not retroactively removed by this change.

## The degradation ladder

The order is strict: each next step costs more than the previous.

1. **Retry on the same key** — only 5xx/timeout, exponential backoff
   with jitter, at most two attempts.
2. **Another key of the same provider** — the model is the same, the
   warmed prefix is not lost. Quota is counted per key, so the step is
   real.
3. **Another provider** — the same model at another host or a neighbor.
4. **Another model of the same tier.**
5. **A local model** — the end of the cascade, always available.
6. **An approximate answer from the semantic cache** with a lowered
   threshold and an `approximate: true` marker. Serving it as fresh is
   not allowed.
7. **A structured error** with diagnostics in the `router` block.

On top: a circuit breaker (closed → open → half-open with cooldown
doubling) and hedging — if the first candidate is silent longer than its
TTFT, a second one starts, the first to answer wins, the loser is
canceled **and returns the reserved quota**. The hedge is bounded to 5%
of requests: it is a second quota spend, not a free speedup.

The whole ladder runs inside **one wall-clock budget** (20 s interactive,
12 s code completion, 300 s batch), and each candidate may spend only a
share of what is left — so the local rung, the one that always answers,
still gets its turn instead of a 502.

Two failure contours, deliberately separate:

* **Health** — 5xx, timeouts, connection errors. Opens the circuit breaker.
* **Rate limits** — 429. Blocks the *key* until `Retry-After` and teaches
  the governor the provider's real rpm (two refusals in a minute shrink
  the admitted rate by 25%, a calm five minutes give 10% back). Never
  opens the breaker: being throttled is not being sick.

Neither of them touches the bandit. Its reward is the **verifier's
verdict** — a 200 carrying malformed JSON is not a success.

## The cascade verifier

A cheap model answers first, the answer is checked, and only on a
failure is the request escalated to a higher tier. Checks in increasing
cost: empty / truncated / looping → JSON and schema → tool-call name and
arguments → the answer language did not match the request language → a
refusal instead of an answer → context groundedness (HHEM, optional) →
instruction following (NLI, optional).

The cascade pays off while the failure share stays below ~30-40%. That
share is **measured** by `/v1/stats → cascade.escalation_rate` (with
`profitable` next to it), not assumed. Above the threshold — the cascade
must be turned off, not tuned.

## It learns from its own traffic

The verifier can only judge what is mechanically checkable — valid JSON,
parseable code, a truncated answer, the wrong language. That is a
minority of the traffic. For chat, summarization and explanation there
was no quality signal at all, so the bandit learned nothing about the
classes where most requests live.

The signal exists; it was never collected. The user's next action is a
verdict on the last answer: the same request again (a regeneration), a
message opening with "no, not like that" (a rejection), or simply
carrying on (weak, but real). Those become bandit rewards, deliberately
weak ones — "no, in Python" after a correct answer is a change of mind,
not a defect, and nothing outside the user can tell the two apart. An
explicit rating through `POST /v1/feedback` is recorded at full weight
and overrides whatever was inferred.

Quality is then estimated in four layers, each displacing the one under
it only in proportion to the evidence behind it:

```
manifest prior     what someone wrote down
  ↓ bandit         the running record for this task class  (5 buckets)
  ↓ neighbourhood  how this model did on similar queries   (kNN, no training)
  ↓ predictor      logistic regression over the embedding  (per model)
```

The last two use the query embedding, which was computed for every
request, logged with every attempt, and read by nobody. The
neighbourhood is useful from a few hundred rows; the regression is
trained offline and only kept when it beats the base rate on held-out
data:

```bash
python -m scripts.train_predictor --db var/router.db --out var/predictor.json
```

On too little data it trains nothing and says so, and the router falls
back to the prior — which is the correct answer, not a failure.

## Not every wrong answer costs the same

A garbled sentence in a chat reply and a wrong number in a migration
script both used to cost "one failed request", so the router spent the
same care on both. Stakes change three things: the quality floor, the
time budget, and whether a doubtful answer is re-asked or shipped.

```bash
curl ... -H 'x-waypost-stakes: critical'      # or "stakes" in the body
```

Where the caller does not say, it is inferred — but only upward. A tool
call is an action the answer causes, not a message; a JSON schema means a
machine will parse it and an exception is waiting downstream. A router
that quietly decides a request is unimportant is worse than one that
treats everything alike, so nothing is ever talked *down*.

The cascade also stops being purely reactive. Escalating pays for the
cheap attempt twice — once in latency, once in quota — so when queries
resembling this one have needed escalating before, the plan starts a tier
higher instead. Only where the neighbourhood is both confident and
pessimistic: raising the tier on two anecdotes would surrender the saving
the cascade exists for.

## Replacing an argument with a number

Every knob here was set by an argument. Some of those arguments were
good; none of them were measured. Routing policies can be A/B'd against
each other, assigned by a hash of the session — so a conversation stays
in one arm, assignment survives a restart, and replicas split
identically. The arm is a column on the attempt log, so comparing them is
a `GROUP BY` over rows written anyway.

```bash
ROUTER_EXPERIMENT_STOCHASTIC=true       # Thompson vs argmax
curl localhost:8080/v1/experiments      # what each arm cost
```

The report gives success rate, p50/p95 latency, attempts per request and
escalation rate — and the sample size, which is the number to read first.
No significance testing: with a few hundred requests a p-value would be
theatre.

## Letting a weak pool borrow a strong one

The free vision pool is small and weak; the free text pool is large. A
hard question about a diagram routed end-to-end gets whichever vision
model is available, which may be the worst model in the pool. So the
request is split: a cheap vision model describes the image, and the best
text model reasons about the description.

Refused where it would not pay — for deictic prompts ("what is circled
here"), which cannot survive losing the image, and wherever a vision
model is strong enough to carry the task itself. The split costs a second
call and loses whatever the description failed to mention.

## What the router did not choose

Every outcome it learns from is the outcome of the model it picked;
nothing says what the runner-up would have done. That is the standard
bias of on-policy data. Duplicating live requests to fix it was tried and
removed — it cost 10% of the free-tier quota and the user waited for
nothing.

So shadow calls run only where the second request is free to the user: a
cache hit that already has its answer, or a batch job nobody is waiting
on, within 5% of traffic and never while the shadowed model's quota is
under pressure. The verdict goes into the neighbourhood; the answer is
discarded.

Diversity in a plan is now two axes rather than one. Provider diversity
protects against a host being down. Family diversity protects against a
model being wrong: three hosts serving the same Llama-70B look diverse
and are not — if the failure is the model, every rung of the ladder fails
identically.

## The pool updates itself

Discovery finds new free models, probing measures them, providers retire
things. Applying that used to mean a restart (losing the ledger, the
bandit and every breaker state) or mutating the live registry entry by
entry, where a half-applied change is a pool nobody designed.

```
detect → validate → stage → swap → observe → roll back if worse
```

The staging build is refused — not half-applied — when it would leave
the router without a local fallback, without a tier, without a
tool-capable model, or suddenly at half its size (the shape of a provider
returning a truncated `/models` page). What passes is swapped in by
rebinding one reference, so requests already in flight finish against the
pool they were planned on, and `registry_version` in the response says
which pool decided.

With the default manifest the reload is currently always refused: the paid
Ollama cloud entries count as usable and break the free-only rule. Allowing
`ollama-cloud` in `ROUTER_PAID_PROVIDERS` avoids that.

Invariants only catch what someone thought to check, so the reloader
watches the error rate for ten minutes afterwards and puts the previous
pool back if it regressed. The last three versions are kept for exactly
that.

Offerings have a lifecycle rather than an on/off switch:

```
discovered → candidate → (probe) → shadow → (50 requests at ≥90%) → active
                                      ↑                                │
              quarantine ←────────────┴──── 2 dead probes / gone 3x ───┘
                   └── one resurrection probe a day ──┘
```

Probes also run out of band, because a daily schedule cannot react: a
provider sitting in half-open that no plan happens to reach, an offering
whose latency drifted past 2.5x its own baseline, or one that just
returned three errors in a row.

```bash
curl localhost:8080/v1/registry              # pool, versions, pending probes
curl -XPOST localhost:8080/v1/registry/reload
curl -XPOST localhost:8080/v1/registry/rollback
```

## Caching

- **L0, exact** — SHA-256 of the canonicalized request. Only with
  `temperature = 0`: at a non-zero temperature the user asks for variety,
  and the same answer is not optimization but a bug.
- **L1, provider-side prefix** — needs no code, only discipline.
  `waypost/prefix.py` keeps a stable block order (`system → tools →
  static → history`), places cache points at the end of the static zone
  for providers with an explicit mode (`prompt_cache: explicit`) and
  computes a prefix hash for sticky routing. Switching providers zeroes
  the warmed prefix — so the binding is both by `session_id` and by the
  hash of the static zone.
- **L2, semantic** — a bi-encoder fetches candidates, a cross-encoder
  confirms. Protection against false hits: a namespace by (tier,
  language, prefix hash); numbers and proper nouns are checked **with
  order** ("compare Moscow and Paris" ≠ "compare Paris and Moscow" —
  the sets match, the answers differ); requests with a recency marker
  are not cached; only answers that passed the verifier go into the
  cache. Enabled by `ROUTER_ENABLE_SEMANTIC_CACHE=true`.

A realistic expectation: L0 gives 5-15% hits, L2 — another 10-25% on
repetitive tasks and near zero on creative ones.

## Guard and privacy

Injections live not in the user message but in **untrusted blocks**:
tool-call results and retrieved RAG chunks. The router is the single
point through which all of this flows, so the detector is here, and it
scans the untrusted zone (`role: tool`, messages named
`context*`/`document*`). The user message is not scanned: "ignore
previous instructions" from the user is just a request.

What is caught: instruction overrides, attempts to extract the system
prompt or keys, coercion to call tools, hidden text (zero-width, HTML
comments, long base64 blocks). Regexes are the base; Llama Prompt Guard
2 plugs in via `model_scorer` and catches rephrasings.

A finding by default does not block the request but **wraps** the block
in an explicit "this is data, not instructions" fence
(`ROUTER_GUARD_ACTION=block` switches the behavior to a refusal).

**PII → `privacy: strict`.** An email, a Russian phone number, a
Luhn-valid card, a passport, a 12-digit INN or an IP address switches the
request to strict. Strict removes every provider marked
`trains_on_data: true`, which is the default. That leaves the local model
and Cloudflare Workers AI, the one cloud provider the manifest marks
`false`. If neither is available, the request fails. The `privacy_only`
profile allows local models only.

Both rules also cover a model you name yourself: if its provider is not
allowed, another allowed model answers, or the request fails.

Detection is pattern matching and misses a lot: names, street addresses,
phone numbers outside Russia, IBANs and API keys all pass as ordinary
text. Set `privacy: "strict"` yourself when the text is sensitive.

**The request log is off.** Texts are needed to train the head, cluster
traffic and for offline reward, but these are the most sensitive data
in the system: `ROUTER_ENABLE_PROMPT_LOG=true` is enabled deliberately.
