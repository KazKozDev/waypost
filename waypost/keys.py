"""Secure API key storage and management for Waypost providers.

Handles safe persistence to macOS Keychain and local project .env file (chmod 0600),
updating active in-memory environment variables, and masking keys for UI display.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from . import keychain

_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = _ROOT / ".env"

# Providers the UI manages keys for: free tiers, plus paid ones allowed by
# ROUTER_PAID_PROVIDERS (Groq Developer, Meta contributor)
PROVIDER_DEFS: list[dict[str, Any]] = [
    {
        "id": "groq",
        "name": "Groq",
        "env_var": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "description": "Ultra-fast LPU inference (Kimi, Compound, Llama 3.3)",
        "doc_url": "https://console.groq.com/keys",
    },
    {
        "id": "gemini",
        "name": "Google Gemini",
        "env_var": "GEMINI_API_KEY",
        "alt_env_vars": ["GOOGLE_API_KEY"],
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "description": "Google AI Studio free tier (Gemini 2.5 / 3.5 / 3.7 Flash)",
        "doc_url": "https://aistudio.google.com/app/apikey",
    },
    {
        "id": "nvidia",
        "name": "NVIDIA NIM",
        "env_var": "NVIDIA_API_KEY",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "description": "Free cloud tier for Nemotron, Llama, Qwen models",
        "doc_url": "https://build.nvidia.com",
    },
    {
        "id": "cerebras",
        "name": "Cerebras",
        "env_var": "CEREBRAS_API_KEY",
        "base_url": "https://api.cerebras.ai/v1",
        "description": "Wafer-scale high-throughput free tier (GPT-OSS, Llama, Gemma)",
        "doc_url": "https://cloud.cerebras.ai",
    },
    {
        "id": "openrouter",
        "name": "OpenRouter",
        "env_var": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "description": "Free model catalog (Gemma, Minimax, Nemotron, GLM :free)",
        "doc_url": "https://openrouter.ai/keys",
    },
    {
        "id": "mistral",
        "name": "Mistral AI",
        "env_var": "MISTRAL_API_KEY",
        "base_url": "https://api.mistral.ai/v1",
        "description": "Free experimentation tier (Codestral, Mistral Small & Large)",
        "doc_url": "https://console.mistral.ai/api-keys",
    },
    {
        "id": "siliconflow",
        "name": "SiliconFlow",
        "env_var": "SILICONFLOW_API_KEY",
        "base_url": "https://api.siliconflow.cn/v1",
        "description": "Free cloud inference for DeepSeek-R1 and Qwen models",
        "doc_url": "https://cloud.siliconflow.cn",
    },
    {
        "id": "zhipu",
        "name": "Zhipu AI (GLM)",
        "env_var": "ZHIPU_API_KEY",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "description": "Free tier for GLM-4 Flash with 200K context window",
        "doc_url": "https://open.bigmodel.cn",
    },
    {
        "id": "requesty",
        "name": "Requesty",
        "env_var": "REQUESTY_API_KEY",
        "base_url": "https://router.requesty.ai/v1",
        "description": "200 free requests a day (Nemotron 3, Gemma 4)",
        "doc_url": "https://app.requesty.ai/api-keys",
    },
    {
        "id": "cohere",
        "name": "Cohere",
        "env_var": "COHERE_API_KEY",
        "base_url": "https://api.cohere.ai/compatibility/v1",
        "description": "Trial key: 1,000 calls a month, no commercial use (Command A)",
        "doc_url": "https://dashboard.cohere.com/api-keys",
    },
    {
        "id": "amd",
        "name": "AMD Token Factory",
        "env_var": "AMD_TOKEN_FACTORY_API_KEY",
        "base_url": "https://developer.amd.com.cn/radeon/api/v1",
        "description": "China site, daily allowance (DeepSeek V4.1, GLM 5.3, Qwen 4)",
        "doc_url": "https://developer.amd.com.cn/login",
    },
    {
        "id": "freeinference",
        "name": "FreeInference (Harvard)",
        "env_var": "FREEINFERENCE_API_KEY",
        "base_url": "https://freeinference.org/v1",
        "description": "Daily quota; prompts are logged for research (GLM 5.3, DeepSeek V4)",
        "doc_url": "https://freeinference.org",
    },
    {
        "id": "ollama",
        "name": "Ollama Cloud",
        "env_var": "OLLAMA_API_KEY",
        "base_url": "https://ollama.com/v1",
        "description": "Cloud hosting with free quotas for cloud-prefixed models",
        "doc_url": "https://ollama.com",
    },
    {
        "id": "meta",
        "name": "Meta Muse",
        "env_var": "META_API_KEY",
        "base_url": "https://api.meta.ai/v1",
        "description": "Paid per token; contributor models covered by a coupon",
        "doc_url": "https://api.meta.ai",
    },
]


def mask_key(val: str | None) -> str:
    """Returns a masked key for safe UI display (e.g. gsk_•••••••• or ••••3aF9)."""
    if not val:
        return ""
    s = val.strip()
    if len(s) <= 8:
        return "••••••••"
    prefix = s[:4]
    suffix = s[-4:]
    return f"{prefix}••••••••{suffix}"


def get_active_key(env_var: str, alt_env_vars: list[str] | None = None) -> str | None:
    """Reads key value from environment, Keychain, or .env file."""
    candidates = [env_var] + (alt_env_vars or [])
    for var in candidates:
        v = os.environ.get(var)
        if v:
            return v
        kc_val = keychain.get(var)
        if kc_val:
            return kc_val
    return None


def key_names() -> set[str]:
    """Every variable a provider's key may live in."""
    return {
        name
        for p in PROVIDER_DEFS
        for name in (p["env_var"], *p.get("alt_env_vars", []))
    }


def is_valid_key(value: str) -> bool:
    """One printable token: a line break would write a second setting."""
    return bool(value) and value.isprintable() and not any(c.isspace() for c in value)


def update_env_file(changes: dict[str, str | None], path: Path | None = None) -> None:
    """Set (or, for None, remove) variables in an env file and leave every
    other line as it is. The file is replaced in one step and is private
    from the start; if it cannot be read, nothing is written."""
    target = (path or ENV_FILE).resolve()
    lines = target.read_text(encoding="utf-8").splitlines() if target.exists() else []
    out: list[str] = []
    written: set[str] = set()
    for line in lines:
        name = line.partition("=")[0].strip()
        if "=" not in line or name not in changes:
            out.append(line)
        elif changes[name] is not None and name not in written:
            out.append(f"{name}={changes[name]}")
            written.add(name)
    out += [f"{k}={v}" for k, v in changes.items() if v is not None and k not in written]

    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".env.")  # mode 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("\n".join(out) + "\n")
        os.replace(tmp, target)
    except BaseException:
        os.unlink(tmp)
        raise


def save_key(env_var: str, key_value: str) -> bool:
    """Stores key in Keychain, updates .env with 0600 perms, and sets
    os.environ. Returns whether the Keychain write succeeded — the caller
    reports it instead of promising "saved to Keychain" unconditionally.
    """
    clean_val = key_value.strip()
    if not clean_val:
        return False

    # The file first: if it cannot be updated, nothing else changes either.
    update_env_file({env_var: clean_val})
    os.environ[env_var] = clean_val
    return keychain.put(env_var, clean_val)


def delete_key(env_var: str, alt_env_vars: list[str] | None = None) -> None:
    """Removes key from Keychain, .env and os.environ."""
    candidates = [env_var] + (alt_env_vars or [])
    update_env_file({var: None for var in candidates})
    for var in candidates:
        os.environ.pop(var, None)
        keychain.delete(var)
