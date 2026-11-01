"""Load model settings from .env and data/api_configs.json."""

from __future__ import annotations

import json
import os
import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from agent.atomic import write_text_atomic

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
CONFIG_PATH = PROJECT_ROOT / "data" / "api_configs.json"
CONFIG_EXAMPLE_PATH = PROJECT_ROOT / "data" / "api_configs.example.json"


@dataclass(frozen=True)
class ModelConfig:
    provider: str
    model_id: str
    base_url: str
    api_key_env: str | None = None
    api_key: str | None = None
    native_web: dict[str, Any] | None = None  # how to switch on the provider's own web search
    reasoning: str = ""  # how this provider takes a thinking-effort setting (see REASONING_KINDS)

    @property
    def api_key_value(self) -> str | None:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            return os.getenv(self.api_key_env)
        return None


def load_environment() -> None:
    load_dotenv(BACKEND_ROOT / ".env")
    load_dotenv(PROJECT_ROOT / ".env")


def load_config() -> dict[str, Any]:
    load_environment()
    base_path = CONFIG_PATH if CONFIG_PATH.exists() else CONFIG_EXAMPLE_PATH
    data = read_json_object(base_path, str(base_path))
    local_path = local_config_path()
    if local_path.exists():
        local = read_json_object(local_path, "data/api_configs.local.json")
        replace_base = bool(local.pop("_replace_base", False))
        data = local if replace_base else deep_merge(data, local)
    if not isinstance(data, dict):
        raise ValueError("data/api_configs.json must be a JSON object.")
    return data


def save_config(data: dict[str, Any], path: Path | None = None) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("model config must be a JSON object.")
    target = path or local_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    saved = copy.deepcopy(data)
    if target.resolve() == local_config_path().resolve():
        saved["_replace_base"] = True
    write_text_atomic(target, json.dumps(saved, ensure_ascii=False, indent=2) + "\n")
    from tools import security

    security.protect_file(target)
    return load_config()


def public_config(data: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return model configuration that is safe to expose to the UI or model."""

    public = copy.deepcopy(data if data is not None else load_config())
    public.pop("_replace_base", None)
    providers = public.get("providers", {})
    if isinstance(providers, dict):
        for provider in providers.values():
            if not isinstance(provider, dict):
                continue
            direct_key = provider.pop("api_key", None)
            env_name = optional_string(provider.get("api_key_env"))
            provider["has_api_key"] = bool(direct_key or (env_name and os.getenv(env_name)))
    return public


def merge_config_secrets(current: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    """Preserve stored API keys when a sanitized UI payload is saved."""

    merged = copy.deepcopy(incoming)
    current_providers = current.get("providers", {})
    providers = merged.get("providers", {})
    if not isinstance(providers, dict):
        return merged
    for name, provider in providers.items():
        if not isinstance(provider, dict):
            continue
        provider.pop("has_api_key", None)
        current_provider = current_providers.get(name, {}) if isinstance(current_providers, dict) else {}
        incoming_key = optional_string(provider.get("api_key"))
        if incoming_key:
            provider["api_key"] = incoming_key
        elif isinstance(current_provider, dict) and optional_string(current_provider.get("api_key")):
            provider["api_key"] = current_provider["api_key"]
        else:
            provider.pop("api_key", None)
    return merged


def list_model_items(data: dict[str, Any] | None = None) -> list[dict[str, str]]:
    config = data if data is not None else load_config()
    providers = config.get("providers", {})
    items: list[dict[str, str]] = []
    if not isinstance(providers, dict):
        return items
    for provider_name, provider in providers.items():
        if not isinstance(provider, dict):
            continue
        raw_models = provider.get("models", [])
        if not isinstance(raw_models, list):
            continue
        for item in raw_models:
            if isinstance(item, str) and item:
                items.append({"label": f"{provider_name}:{item}", "value": f"{provider_name}:{item}"})
            elif isinstance(item, dict) and isinstance(item.get("id"), str):
                model_id = item["id"]
                alias = item.get("alias") if isinstance(item.get("alias"), str) else model_id
                items.append({"label": f"{provider_name}:{alias}", "value": f"{provider_name}:{model_id}"})
    return items


def default_model_chain(data: dict[str, Any] | None = None) -> list[str]:
    """Ordered ``provider:model`` values to try for the default model.

    ``model_priority`` is the full user-sorted list and ``model_priority_cutoff`` says how
    many of its first (still existing) models are used. Models below the cutoff are never
    tried, even when every model above it fails.
    """

    config = data if data is not None else load_config()
    order = config.get("model_priority")
    cutoff = config.get("model_priority_cutoff")
    if not isinstance(order, list) or isinstance(cutoff, bool) or not isinstance(cutoff, int) or cutoff < 1:
        return []
    available = {item["value"] for item in list_model_items(config)}
    chain: list[str] = []
    for value in order:
        if isinstance(value, str) and value in available and value not in chain:
            chain.append(value)
    return chain[:cutoff]


def sync_default_from_priority(data: dict[str, Any]) -> dict[str, Any]:
    """Keep ``default_provider``/``default_model`` pointing at the head of the chain."""

    chain = default_model_chain(data)
    if chain:
        provider, _, model_id = chain[0].partition(":")
        data["default_provider"] = provider
        data["default_model"] = model_id
    return data


def models_to_try(requested: str | None = None) -> list[str | None]:
    """Models for one request: the whole default chain, or just the explicit choice.

    A model picked on purpose that is not the chain head never falls back; the
    ``AI_AGENT_DEFAULT_MODEL`` override also bypasses the chain.
    """

    if not requested and os.getenv("AI_AGENT_DEFAULT_MODEL"):
        return [requested]
    try:
        chain = default_model_chain()
    except (OSError, ValueError):
        return [requested]
    if not chain:
        return [requested]
    if requested and not same_model(requested, chain[0]):
        return [requested]
    return list(chain)


def same_model(left: str, right: str) -> bool:
    if left == right:
        return True
    try:
        a, b = get_model_config(left), get_model_config(right)
    except ValueError:
        return False
    return (a.provider, a.model_id) == (b.provider, b.model_id)


def local_config_path() -> Path:
    return CONFIG_PATH.with_name("api_configs.local.json")


def read_json_object(path: Path, label: str) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a JSON object.")
    return data


def deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def get_model_config(model: str | None = None) -> ModelConfig:
    data = load_config()
    providers = data.get("providers", {})
    if not isinstance(providers, dict):
        raise ValueError("`providers` must be an object in data/api_configs.json.")

    default_provider = str(data.get("default_provider") or "deepseek")
    requested_model = model or os.getenv("AI_AGENT_DEFAULT_MODEL") or data.get("default_model")
    if not requested_model:
        raise ValueError("No model selected.")

    if ":" in requested_model:
        provider_name, model_name = requested_model.split(":", 1)
    else:
        provider_name, model_name = default_provider, str(requested_model)

    provider = providers.get(provider_name)
    if not isinstance(provider, dict):
        raise ValueError(f"Unknown provider: {provider_name}")

    model_id = find_model_id(provider, model_name)
    base_url = str(provider.get("base_url") or provider.get("url") or "").rstrip("/")
    if not base_url:
        raise ValueError(f"Provider {provider_name} is missing base_url.")

    return ModelConfig(
        provider=provider_name,
        model_id=model_id,
        base_url=base_url,
        api_key_env=optional_string(provider.get("api_key_env")),
        api_key=optional_string(provider.get("api_key")),
        native_web=resolve_native_web(provider),
        reasoning=resolve_reasoning_kind(provider),
    )


# Providers expose their built-in web search/fetch differently. A provider's `native_web` setting is either
# the name of a preset or {"body": {...}, "tools": [...]}: `body` is merged into the chat-completions request
# and `tools` are appended to the request's tools.
#
# A third shape exists: providers that offer search and fetch as separate authenticated endpoints instead of a
# request flag (DeepSeek: POST /v1/tools/search and /v1/tools/fetch). Those are `endpoints`: {"search": path,
# "fetch": path}, exposed to the model as the nativeWebSearch and webFetch tools.
NATIVE_WEB_PRESETS: dict[str, dict[str, Any]] = {
    "openrouter": {"body": {"plugins": [{"id": "web"}]}},
    "dashscope": {"body": {"enable_search": True}},
    "deepseek": {"endpoints": {"search": "/v1/tools/search", "fetch": "/v1/tools/fetch"}},
}


def resolve_native_web(provider: dict[str, Any]) -> dict[str, Any] | None:
    raw = provider.get("native_web")
    if raw is None and "api.deepseek.com" in str(provider.get("base_url") or provider.get("url") or ""):
        raw = "deepseek"  # DeepSeek's official API works out of the box
    if isinstance(raw, str):
        preset = NATIVE_WEB_PRESETS.get(raw.strip().lower())
        return copy.deepcopy(preset) if preset else None
    if not isinstance(raw, dict):
        return None
    body = raw.get("body") if isinstance(raw.get("body"), dict) else {}
    tools = raw.get("tools") if isinstance(raw.get("tools"), list) else []
    endpoints = raw.get("endpoints") if isinstance(raw.get("endpoints"), dict) else {}
    endpoints = {k: v for k, v in endpoints.items() if k in {"search", "fetch"} and isinstance(v, str) and v.startswith("/")}
    if not (body or tools or endpoints):
        return None
    resolved: dict[str, Any] = {"body": copy.deepcopy(body), "tools": copy.deepcopy(tools)}
    if endpoints:
        resolved["endpoints"] = endpoints
    return resolved


def native_web_providers(data: dict[str, Any] | None = None) -> list[str]:
    """Names of the providers that have native web search configured."""

    config = data if data is not None else load_config()
    providers = config.get("providers", {})
    if not isinstance(providers, dict):
        return []
    return [name for name, provider in providers.items() if isinstance(provider, dict) and resolve_native_web(provider)]


# Providers take the thinking effort in different request fields; `reasoning` on a provider picks one
# (or "none" to never send it). Without it the kind is guessed from the base URL.
REASONING_KINDS = ("deepseek", "openai", "openrouter", "dashscope", "none")


def resolve_reasoning_kind(provider: dict[str, Any]) -> str:
    explicit = str(provider.get("reasoning") or "").strip().lower()
    if explicit in REASONING_KINDS:
        return explicit
    base = str(provider.get("base_url") or provider.get("url") or "").lower()
    for marker, kind in (
        ("api.deepseek.com", "deepseek"),
        ("api.openai.com", "openai"),
        ("openrouter.ai", "openrouter"),
        ("dashscope", "dashscope"),
    ):
        if marker in base:
            return kind
    return "none"


def native_endpoint_kinds(model: str | None = None) -> tuple[str, ...]:
    """Which hosted endpoints ("search", "fetch") the model's provider offers as tools."""

    try:
        native = get_model_config(model).native_web or {}
    except (OSError, ValueError):
        return ()
    endpoints = native.get("endpoints") or {}
    return tuple(kind for kind in ("search", "fetch") if kind in endpoints)


def native_web_supported(model: str | None = None) -> bool:
    try:
        return get_model_config(model).native_web is not None
    except (OSError, ValueError):
        return False


def find_model_id(provider: dict[str, Any], model_name: str) -> str:
    models = provider.get("models", [])
    if isinstance(models, list):
        for item in models:
            if isinstance(item, str) and item == model_name:
                return item
            if isinstance(item, dict):
                model_id = item.get("id")
                alias = item.get("alias")
                if model_name in {model_id, alias} and isinstance(model_id, str):
                    return model_id

    default_model = provider.get("default_model")
    if model_name == default_model and isinstance(default_model, str):
        return default_model

    return model_name


def load_system_prompt(
    *,
    web_search: bool = False,
    web_search_mode: str | None = None,
    rag_mode: str = "off",
    curl_mode: str = "off",
    python_mode: str = "off",
    file_reader_mode: str = "off",
    file_editor_mode: str = "off",
    mcp_mode: str = "off",
    history_mode: str = "off",
    instruction_text: str | None = None,
    core_memory: str = "",
    rag_context: str | None = None,
    web_search_results: list[str] | None = None,
    rag_results: list[str] | None = None,
    conversation_summary: str | None = None,
    include_tool_rules: bool = False,
    include_context_rules: bool = False,
    tool_error: str | None = None,
) -> str:
    from prompts.system import build_system_prompt

    return build_system_prompt(
        web_search=web_search,
        web_search_mode=web_search_mode,
        rag_mode=rag_mode,
        curl_mode=curl_mode,
        python_mode=python_mode,
        file_reader_mode=file_reader_mode,
        file_editor_mode=file_editor_mode,
        mcp_mode=mcp_mode,
        history_mode=history_mode,
        instruction_text=instruction_text,
        core_memory=core_memory,
        rag_context=rag_context,
        web_search_results=web_search_results,
        rag_results=rag_results,
        conversation_summary=conversation_summary,
        include_tool_rules=include_tool_rules,
        include_context_rules=include_context_rules,
        tool_error=tool_error,
    )


def optional_string(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None
