# Waypost — LLM router for free tiers

Give your apps one local address and keep getting answers when a free tier runs out.

Waypost tracks the quota left on every key you add. When a provider refuses a request, the same request goes to another free model.

[![Waypost tracks free AI quotas, retries rate-limited requests and picks a model for each task through one OpenAI-compatible API](docs/images/waypost-demo.gif)](docs/images/waypost-demo.mp4)

OpenAI-compatible API · Free models only by default · First answer without a key

---

> [!WARNING]
> **Free models are often paid for with your data.** Providers may store your prompts and use them to train their models, including the two that work without a key. Do not send passwords, client data or private code. [Where your data goes](docs/configuration.md#where-your-data-goes)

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

Open `http://127.0.0.1:8080` and ask something. Two public endpoints answer without a key, at 2 or 3 requests a minute, so **add a key before real use** on the Providers page.

## Use free LLM models in any OpenAI client

Change `base_url` and ask for the model `auto`:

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

Streaming and tool calls work the same way.

## Combine free API tiers from several providers

OpenRouter, Groq, Gemini, Mistral, NVIDIA NIM, Cloudflare Workers AI and [seven more](docs/providers.md). Every key you add is one more quota, and a second key for the same provider counts too.

## Keep personal data away from providers that train on it

Waypost looks for emails, bank cards and similar data, and sends those requests only to a local model or Cloudflare Workers AI. With neither set up, it refuses them. Names and street addresses are not detected.

## Get one answer from several models

- **Mixture of Agents** asks several models and has one large model write the final answer from their drafts.
- **[Swarm](docs/swarm.md)** gives a longer task to agents that share a board and check each other's results. They can search the web and, on macOS, run Python in a sandbox.

Both use many requests, so add a few keys first.

## Documentation

| Page | What is inside |
|---|---|
| [Configuration and limits](docs/configuration.md) | Settings, where your data goes, known limits |
| [How routing works](docs/routing.md) | How a model is picked and what happens when it fails |
| [Reference](docs/reference.md) | API endpoints, commands, metrics |
| [macOS app and development](docs/development.md) | Menu-bar app, running the tests |

---

<div align="center">

![macOS](https://img.shields.io/badge/macOS-333?style=flat-square&logo=apple&logoColor=fff)
![Linux](https://img.shields.io/badge/Linux-333?style=flat-square&logo=linux&logoColor=fff)
![Python 3.11+](https://img.shields.io/badge/Python-3.11+-333?style=flat-square&logo=python&logoColor=fff)
![MIT licence](https://img.shields.io/badge/License-MIT-333?style=flat-square)

[Issues](https://github.com/KazKozDev/waypost/issues) · [LICENSE](https://github.com/KazKozDev/waypost/blob/master/LICENSE) · [LinkedIn](https://www.linkedin.com/in/kazkozdev/)

</div>
