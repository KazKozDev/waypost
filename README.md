# Waypost — LLM router for free tiers with an OpenAI-compatible API

Point your apps at one local address and let it find a free model that still has quota.

Free tiers run out by the minute and by the day. Waypost counts what is left on every key, and when one provider refuses, the same request goes to the next.

![Waypost chat: an answer with the model, provider, latency, tokens and price under it](https://raw.githubusercontent.com/KazKozDev/waypost/master/docs/images/chat.png)

Runs on your machine · Free models only by default · Works before you add a key

---

## Quick start

You need Python 3.11 or newer. No key is required for the first answer.

```bash
git clone https://github.com/KazKozDev/waypost.git
cd waypost
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env
python -m waypost.server
```

In another terminal:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Name the capital of Portugal in one word."}]}'
```

The answer has the usual OpenAI shape plus a `router` block that says who answered (trimmed):

```json
{
  "choices": [{"message": {"role": "assistant", "content": "Lisbon"}}],
  "router": {"provider": "kilo", "model": "kilo-auto/free", "cache": "miss", "attempts": 1}
}
```

Without keys you share two small public endpoints, and OVHcloud allows 2 requests a minute. **Add at least one key before real use**: open `http://127.0.0.1:8080/providers` or edit `.env`.

## Use free LLM models from any OpenAI client

Change `base_url` and leave the model on `auto`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
reply = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Name the capital of Spain in one word."}],
)
print(reply.choices[0].message.content)
```

Streaming, tool calls and `/v1/responses` go through the same routing. Waypost also serves `/v1/embeddings`, `/v1/rerank` and `/v1/batches`. The full list is in the [reference](docs/reference.md).

## Combine the free tiers of several providers

Each key you add is one more quota. A second key of the same provider, such as `GROQ_API_KEY_2`, is tried before the model changes.

| Provider | Key | Free limits |
|---|---|---|
| OpenRouter | `OPENROUTER_API_KEY` | 20 a minute, 50 a day |
| Groq | `GROQ_API_KEY` | 30 a minute, 1,000 a day |
| NVIDIA NIM | `NVIDIA_API_KEY` | 40 a minute |
| Mistral | `MISTRAL_API_KEY` | 30 a minute |
| Gemini | `GEMINI_API_KEY` | 10 a minute, 250 a day |
| Zhipu GLM | `ZHIPU_API_KEY` | 10 a minute, 200 a day |
| Cloudflare Workers AI | `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` | 300 a minute |
| Requesty | `REQUESTY_API_KEY` | 200 a day, one at a time |
| Cohere trial, non-commercial use only | `COHERE_API_KEY` | 1,000 a month |
| AMD Token Factory, China site | `AMD_TOKEN_FACTORY_API_KEY` | 20 a minute and a daily allowance |
| FreeInference, Harvard; prompts are logged for research | `FREEINFERENCE_API_KEY` | a daily quota that varies |
| OVHcloud | none | 2 a minute |
| Kilo Code | none | 3 a minute |

Providers change these limits. Waypost lowers its own pace when it gets a 429. Paid models are skipped until you name them in `ROUTER_PAID_PROVIDERS`. See [providers and keys](docs/providers.md).

## Keep personal data away from providers that train on it

Send `"privacy": "strict"`, and every provider marked as training on data is removed from the choice. Waypost switches this on by itself when it finds an email, a bank card, an IP address, or a Russian phone number, passport or tax ID.

| What | Where it goes |
|---|---|
| Your prompts | To the provider that answers; its name is in the `router` block |
| Strict requests | To a local model or Cloudflare Workers AI. If you have neither, the request fails |
| Keys | `.env`, or the macOS Keychain after `waypost keys keychain --purge` |
| Cached answers, quotas, routing history | `var/router.db` on your disk |
| A log of prompt texts | Off unless you set `ROUTER_ENABLE_PROMPT_LOG=true` |

Detection uses patterns, so it misses names and addresses. For local models only, send `"profile": "privacy_only"`.

## How it works

```text
request → privacy and injection check → cache → pick a model → send → check the answer
                                                     ↑            │            │
                                                     └─ next key, provider or model ─┘
```

1. Models that cannot do the job are filtered out: no quota left, no tool support, wrong data policy.
2. The rest are scored by quality on this kind of task, speed, remaining quota and reliability.
3. On a refusal, a timeout or a broken answer, the request moves to the next candidate within one time budget.
4. Checks on the answers and your ratings change the scores for next time.

The reasoning behind each step is in [how routing works](docs/routing.md).

## Configuration

Settings are environment variables or lines in `.env`. All are optional.

| Variable | Default | What it does |
|---|---|---|
| `ROUTER_PORT` | `8080` | Port to listen on |
| `ROUTER_HOST` | `127.0.0.1` | Address to listen on |
| `ROUTER_API_TOKEN` | empty | Bearer token for other devices. Without it they are refused |
| `ROUTER_FREE_ONLY` | `true` | Use free models only |
| `ROUTER_PAID_PROVIDERS` | empty | Paid providers or models you allow, separated by commas |
| `ROUTER_ENABLE_LOCAL_MODELS` | `true` | `false` keeps Waypost off model servers on this computer |
| `ROUTER_ENABLE_PROBE` | `true` | Measure models once a day; this spends some quota |
| `ROUTER_MAX_ATTEMPTS` | `4` | Candidates to try per request |
| `ROUTER_SEARCH_MCP_COMMAND` | empty | MCP server that gives the chat web search |

Models and their limits live in [`config/providers.yaml`](config/providers.yaml).

## Limitations

- One user, one machine. Running several copies needs Redis, see the [reference](docs/reference.md#more-than-one-replica).
- Windows is untested. The menu-bar app needs a Mac with Apple silicon and macOS 14.
- With the default settings, models found while the server runs are not added to the pool: the reload is refused because of the paid Ollama cloud entries.
- Task and language rules are tuned for English and Russian.

<details>
<summary>macOS app, agent swarm, development</summary>

### macOS menu-bar app

Starts the server, shows its status and opens the chat. Building it needs the Xcode command line tools.

```bash
./macos/build.sh
open build/Waypost.app
```

Without building, double-click `waypost-server.command` in Finder.

### Agent swarm

Several agents split a task, work on it through Waypost and check each other's results. Start the server first.

```bash
pip install -e '.[swarm]'
waypost-swarm run --task 'Design and document a CSV reconciliation library' --run-dir var/swarm/example
```

The Swarm tab does the same in the browser. Agents can run Python only on macOS, inside the system sandbox. See the [swarm guide](docs/swarm.md).

### Development

```bash
pip install -e '.[dev]'
python -m pytest -q
```

The tests replace every provider with a fake one and use no quota.

</details>

---

<div align="center">

![macOS](https://img.shields.io/badge/macOS-333?style=flat-square&logo=apple&logoColor=fff)
![Linux](https://img.shields.io/badge/Linux-333?style=flat-square&logo=linux&logoColor=fff)
![Python 3.11+](https://img.shields.io/badge/Python-3.11+-333?style=flat-square&logo=python&logoColor=fff)

[Issues](https://github.com/KazKozDev/waypost/issues) · [Routing](docs/routing.md) · [Providers](docs/providers.md) · [Reference](docs/reference.md) · [Swarm](docs/swarm.md) · [LinkedIn](https://www.linkedin.com/in/kazkozdev/)

</div>
