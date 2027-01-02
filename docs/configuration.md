# Configuration and limits

Settings, where your data goes, and what Waypost does not do.

## Settings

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

Models and their limits are in [`config/providers.yaml`](../config/providers.yaml).

More settings are in [`.env.example`](../.env.example), with comments in Russian.

## Where your data goes

| Data | Where it goes |
|---|---|
| Prompts | To the provider named in the `router` block. Waypost treats every cloud provider except Cloudflare Workers AI as training on your data |
| Keys | `.env`, or the macOS Keychain after `waypost keys keychain --purge` |
| Cached answers, quotas, routing history | `var/router.db` on your disk |
| Log of prompt texts | Not kept unless you set `ROUTER_ENABLE_PROMPT_LOG=true` |

What counts as personal data, and which providers strict requests may use: [guard and privacy](routing.md#guard-and-privacy).

## Limitations

- It is built for one person on one computer. Several copies need Redis: see the [reference](reference.md#more-than-one-replica).
- Windows is untested.
- Agents cannot run Python on Linux, because the sandbox exists only on macOS.
- Restart the server after you edit `config/providers.yaml`. With the default settings the automatic reload is refused, because the file also lists paid Ollama cloud models.
- Task and language detection is tuned for English and Russian.
