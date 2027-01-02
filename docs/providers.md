# Providers and keys

Where the keys come from, and how a model is judged free or paid.

The manifest is [config/providers.yaml](../config/providers.yaml). The
limits below are the ones it declares; probing and `x-ratelimit-*` headers
correct them at run time.

| Provider | Key in `.env` | Where to get it | Limits in the manifest |
|---|---|---|---|
| OpenRouter | `OPENROUTER_API_KEY` | openrouter.ai/workspaces/default/keys | 20 RPM, 50 RPD |
| Groq | `GROQ_API_KEY` | console.groq.com/keys | 30 RPM, 1,000 RPD, 8K TPM |
| NVIDIA NIM | `NVIDIA_API_KEY` | build.nvidia.com/settings/api-keys | 40 RPM |
| Mistral | `MISTRAL_API_KEY` | console.mistral.ai/api-keys | 30 RPM, 500K TPM |
| Gemini | `GEMINI_API_KEY` | aistudio.google.com/app/apikey | 10 RPM, 250 RPD |
| Zhipu GLM | `ZHIPU_API_KEY` | open.bigmodel.cn | 10 RPM, 200 RPD |
| Cloudflare Workers AI | `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` | dash.cloudflare.com/profile/api-tokens | 300 RPM |
| Requesty | `REQUESTY_API_KEY` | app.requesty.ai/api-keys | 20 RPM, 200 RPD, one request at a time |
| Cohere (trial key, non-commercial use only) | `COHERE_API_KEY` | dashboard.cohere.com/api-keys | 20 RPM, 8 RPD a model, to stay within 1,000 a month |
| AMD Token Factory (China site) | `AMD_TOKEN_FACTORY_API_KEY` | developer.amd.com.cn/login | 20 RPM |
| FreeInference (logs prompts for research) | `FREEINFERENCE_API_KEY` | freeinference.org | 10 RPM, a guess: none is published |
| OVHcloud | none | | 2 RPM |
| Kilo Code | none | | 3 RPM |

**Multiple keys of one provider.** Add a suffix: `GROQ_API_KEY_2`, `_3` …
This is a separate quota and the second step of the ladder — on a 429 the
router switches to it without changing the model.

**Keychain instead of `.env`.** `waypost keys keychain --purge` moves keys
to the macOS system key store. Lookup order: environment variable →
Keychain (`service="waypost"`, `account=NAME`).

By default **only free models** are used (`ROUTER_FREE_ONLY=true`).

**Subscriptions.** These are declared `free: false` at $0 a token, so
`ROUTER_FREE_ONLY` keeps them out until you allow them by name. Once
allowed, free providers still take easy work first, and the plan's quota
is kept for hard work.

| Provider | Key | Models |
|---|---|---|
| `alibaba-token-plan` (Alibaba Model Studio Token Plan) | `ALIBABA_TOKEN_PLAN_API_KEY`, a plan key (an ordinary Model Studio key is refused) | qwen4-max, qwen4-max-preview, qwen3.8-max, qwen3.8-flash |
| `ollama-cloud` (Ollama cloud models through the local daemon) | the daemon's own sign-in | deepseek-v4-pro, kimi-k3, glm-5.3, gpt-oss:120b and others (`:cloud` tags) |

```bash
ROUTER_PAID_PROVIDERS=alibaba-token-plan,ollama-cloud
```

`ROUTER_PAID_PROVIDERS` also accepts a model pattern, such as
`meta/*-contributor`. The router does not cap the bill, so set a spend
limit at the provider.

## How paid vs free is decided

A mechanism decides (`waypost/pricing.py`), not human memory, and it
decides **fail-closed: unknown → paid**. Evidence by strength:

| Source | What it is | When it fires |
|---|---|---|
| `billed` | the provider billed: `usage.cost > 0` in the response | on the hot path, in `Executor` |
| `api` | prices from `GET /models` (`pricing.prompt` and the like) | at auto-discovery |
| `id` | a `:free` / `-free` suffix in the identifier | at auto-discovery |
| `manifest` | the `free:` field in `config/providers.yaml` | at registry load |
| `unknown` | declared nowhere | → treated as **paid** |

Merge rules: any "paid" overrides any "free"; on a tie, the stronger
source wins. A bill (`billed`) is irreversible within the process
lifetime.

Practical consequences:

* **`free:` in the manifest is required.** A provider without a
  declaration drops out of selection entirely under
  `ROUTER_FREE_ONLY=true`; the server logs a warning at startup. The
  default used to be "free" — that is exactly how a paid model could end
  up in the plan.
* **Paid providers in the manifest are declared `free: false`.** Meta and
  the two subscriptions pass only through `ROUTER_PAID_PROVIDERS`. OpenAI,
  xAI, DeepSeek and Fireworks are not in the manifest.
* **A provider that starts charging is demoted by itself.** If a
  non-zero price appears in `GET /models`, discovery marks the model paid
  and the router stops selecting it — no manifest edit needed.
* **The last line is the bill in the response.** A non-zero `usage.cost`
  (OpenRouter is asked for it explicitly) marks the model paid at once:
  one paid call is the cost of discovery, the next one bypasses it.
* **An explicit request for a paid model does not pass.** Even if a paid
  offering appears in the registry (e.g. via auto-discovery), naming it
  in `model:` under `free_only` does not bypass the filter, it falls
  back to the auto-plan.

```bash
waypost models          # only what the router is allowed to use
waypost models --all    # paid too, with a reference to the verdict source
curl localhost:8080/v1/pricing   # a full breakdown: who, what, and how proven
```

**Providers that cannot charge.** `keyless: true` (no account) and
`never_bills: true` (prices only count against a free daily quota) tell
Waypost to ignore prices and costs those providers report. Requesty and
Cohere do not have it: they can bill, so the checks above apply.

## Keys in CI

Keys are stored as repository secrets and plugged into the `discover`
job: Settings → Secrets and variables → Actions → New repository secret,
the secret name = the variable name. A provider without a secret is
skipped; an invalid key does not fail the pipeline.
