# Waypost — LLM router for free tiers

Give your apps one local address and keep getting answers when a free tier runs out.

Waypost tracks the quota left on every key you add. When a provider refuses a request, the same request goes to another free model.

[![Waypost tracks free AI quotas, retries rate-limited requests and picks a model for each task through one OpenAI-compatible API](docs/images/waypost.gif)](docs/images/waypost.mp4)

OpenAI-compatible API · Free models only by default · First answer without a key

---

## Quick start

You need Python 3.11 or newer.

```bash
git clone https://github.com/KazKozDev/waypost.git
cd waypost
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env
python -m waypost.server
```

Ask something from another terminal:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Name the capital of Portugal in one word."}]}'
```

You get the usual OpenAI response plus a `router` block that says who answered (trimmed):

```json
{
  "choices": [{"message": {"role": "assistant", "content": "Lisbon"}}],
  "router": {"provider": "ovhcloud", "model": "Qwen3.8-27B", "cache": "miss", "attempts": 1}
}
```

For a chat in the browser, open `http://127.0.0.1:8080`.

Without keys, two public endpoints answer: OVHcloud at 2 requests a minute and Kilo Code at 3. **Add a key before real use**, on the `http://127.0.0.1:8080/providers` page or in `.env`.

## Call free LLM models from the OpenAI Python client

Change `base_url` and ask for the model `auto`. Run `pip install openai` first if you do not have it.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
reply = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Name the capital of Spain in one word."}],
)
print(reply.choices[0].message.content)
```

```text
Madrid
```

Streaming, tool calls and the Responses API work through the same address. So do embeddings, reranking and batches: see the [reference](docs/reference.md).

## Combine free API tiers from several providers

Every key adds its own quota. Put a second key for the same provider in `GROQ_API_KEY_2`, and Waypost tries it before changing the model.

| Provider | Variable | Limits Waypost starts with |
|---|---|---|
| OpenRouter | `OPENROUTER_API_KEY` | 20 a minute, 50 a day |
| Groq | `GROQ_API_KEY` | 30 a minute, 1,000 a day |
| Gemini | `GEMINI_API_KEY` | 10 a minute, 250 a day |
| Mistral | `MISTRAL_API_KEY` | 30 a minute |
| NVIDIA NIM | `NVIDIA_API_KEY` | 40 a minute |
| Cloudflare Workers AI | `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` | 300 a minute |
| Zhipu GLM | `ZHIPU_API_KEY` | 10 a minute, 200 a day |
| Requesty | `REQUESTY_API_KEY` | 20 a minute, 200 a day |
| Cohere, non-commercial use | `COHERE_API_KEY` | 20 a minute, 8 a day per model |
| AMD Token Factory, China site | `AMD_TOKEN_FACTORY_API_KEY` | 20 a minute |
| FreeInference, logs prompts for research | `FREEINFERENCE_API_KEY` | 10 a minute |

Providers change their limits, and Waypost slows down when one returns a 429. Where to get each key, and how a model is judged free or paid: [providers and keys](docs/providers.md).

## Keep personal data away from providers that train on it

Add `"privacy": "strict"` to a request. Only a local model or Cloudflare Workers AI may then answer, and with neither set up the request fails with a 503.

Waypost turns strict mode on by itself when it sees an email, a bank card, an IP address, or a Russian phone number, passport or tax ID. It matches patterns, so names and street addresses get through.

| Data | Where it goes |
|---|---|
| Prompts | To the provider named in the `router` block. Most free tiers are marked as training on your data |
| Keys | `.env`, or the macOS Keychain after `waypost keys keychain --purge` |
| Cached answers, quotas, routing history | `var/router.db` on your disk |
| Log of prompt texts | Not kept unless you set `ROUTER_ENABLE_PROMPT_LOG=true` |

## Get one answer from several models

**Mixture of Agents (MoA)** in the chat sends your question to several models, then one large model writes the final answer from their drafts. Three models in two layers use seven requests, so add keys first.

**Swarm** gives a longer task to agents that share a board and check each other's results. Use the Swarm tab, or the command line while the server runs:

```bash
pip install -e '.[swarm]'
waypost-swarm run --task 'Design and document a CSV reconciliation library' --run-dir var/swarm/example
```

A run stops after 200 model calls or 30 minutes by default. Agents can use the internet, and on macOS they run Python in the system sandbox. `--no-network` and `--no-python` turn these off. The result is checked by models, which can be wrong. See the [swarm guide](docs/swarm.md).

## How it works

```text
request → privacy check → cache → pick a model → send → check the answer → reply
                                       ↑           │            │
                                       └── next key, provider or model
```

1. Models that cannot take the request are removed: no quota, no tool support, wrong data policy.
2. The rest are ranked by quality on this kind of task, speed, remaining quota and reliability.
3. After a refusal, a timeout or a broken answer, the next candidate gets the request, within one time limit.
4. Checks and your ratings change the ranking for later requests.

More detail: [how routing works](docs/routing.md).

## Configuration

Set these in `.env` or as environment variables. All are optional.

| Variable | Default | What it does |
|---|---|---|
| `ROUTER_PORT` | `8080` | Port to listen on |
| `ROUTER_HOST` | `127.0.0.1` | Address to listen on |
| `ROUTER_API_TOKEN` | empty | Token other devices must send. Without it they are refused |
| `ROUTER_FREE_ONLY` | `true` | Use free models only |
| `ROUTER_PAID_PROVIDERS` | empty | Paid providers or models you allow, separated by commas. Waypost does not cap the bill |
| `ROUTER_ENABLE_LOCAL_MODELS` | `true` | Allow models that run on this computer |
| `ROUTER_ENABLE_PROBE` | `false` in `.env.example`, `true` without it | Test models once a day, which spends some quota |
| `ROUTER_MAX_ATTEMPTS` | `4` | Candidates to try per request |
| `ROUTER_SEARCH_MCP_COMMAND` | empty | MCP server that gives the chat web search |

Models and their limits are in [`config/providers.yaml`](config/providers.yaml).

## Limitations

- It is built for one person on one computer. Several copies need Redis: see the [reference](docs/reference.md#more-than-one-replica).
- Windows is untested.
- Agents cannot run Python on Linux, because the sandbox exists only on macOS.
- Restart the server after you edit `config/providers.yaml`. With the default settings the automatic reload is refused, because the file also lists paid Ollama cloud models.
- Task and language detection is tuned for English and Russian.

<details>
<summary>macOS menu-bar app and development</summary>

### macOS menu-bar app

It starts the server, shows its status and opens the chat. You need a Mac with Apple silicon, macOS 14 and the Xcode command line tools.

```bash
./macos/build.sh
open build/Waypost.app
```

To start the server without building anything, double-click `waypost-server.command` in Finder.

### Development

```bash
pip install -e '.[dev]'
python -m pytest -q
```

Tests replace providers with fakes and spend no quota.

</details>

---

<div align="center">

![macOS](https://img.shields.io/badge/macOS-333?style=flat-square&logo=apple&logoColor=fff)
![Linux](https://img.shields.io/badge/Linux-333?style=flat-square&logo=linux&logoColor=fff)
![Python 3.11+](https://img.shields.io/badge/Python-3.11+-333?style=flat-square&logo=python&logoColor=fff)
![MIT licence](https://img.shields.io/badge/License-MIT-333?style=flat-square)

[Issues](https://github.com/KazKozDev/waypost/issues) · [LICENSE](https://github.com/KazKozDev/waypost/blob/master/LICENSE) · [Routing](docs/routing.md) · [Providers](docs/providers.md) · [Reference](docs/reference.md) · [Swarm](docs/swarm.md) · [LinkedIn](https://www.linkedin.com/in/kazkozdev/)

</div>
