"""Load providers, routing and sensitivity rules from `harness.toml`.

    [routing]
    default = "claude"

    [providers.claude]
    type = "anthropic"
    model = "claude-opus-5-5"
    clearance = "internal"

    [providers.local]
    preset = "ollama"          # fills type, base_url, api_key, price
    model = "qwen3:14b"
    clearance = "restricted"

    [sensitivity]
    floor = "public"
    [sensitivity.paths]
    "data/customers/*" = "confidential"

Without a config file the harness uses Claude only, cleared for `internal`.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from harness.providers.anthropic import AnthropicConfig, AnthropicProvider
from harness.providers.base import Provider
from harness.providers.openai_compat import OpenAICompatProvider, OpenAIConfig
from harness.redaction import RedactingProvider, Redactor
from harness.router import Router
from harness.sensitivity import Detector, Level

# OpenAI-compatible endpoints. Local presets default to the highest clearance
# and zero cost; cloud presets read their key from an environment variable.
PRESETS: dict[str, dict[str, Any]] = {
    "ollama": {"type": "openai", "base_url": "http://localhost:11434/v1", "api_key": "ollama",
               "clearance": "restricted", "price_input": 0, "price_output": 0},
    "lmstudio": {"type": "openai", "base_url": "http://localhost:1234/v1", "api_key": "lm-studio",
                 "clearance": "restricted", "price_input": 0, "price_output": 0},
    "vllm": {"type": "openai", "base_url": "http://localhost:8000/v1", "api_key": "vllm",
             "clearance": "restricted", "price_input": 0, "price_output": 0},
    "llamacpp": {"type": "openai", "base_url": "http://localhost:8080/v1", "api_key": "llamacpp",
                 "clearance": "restricted", "price_input": 0, "price_output": 0},
    "openai": {"type": "openai", "base_url": "https://api.openai.com/v1", "api_key_env": "OPENAI_API_KEY",
               "vision": True},
    "gemini": {"type": "openai", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "api_key_env": "GEMINI_API_KEY", "max_retries": 5, "vision": True},
    "openrouter": {"type": "openai", "base_url": "https://openrouter.ai/api/v1",
                   "api_key_env": "OPENROUTER_API_KEY"},
    "groq": {"type": "openai", "base_url": "https://api.groq.com/openai/v1", "api_key_env": "GROQ_API_KEY"},
    "deepseek": {"type": "openai", "base_url": "https://api.deepseek.com/v1", "api_key_env": "DEEPSEEK_API_KEY"},
}

_CONNECTION_KEYS = {"type", "preset", "base_url", "api_key", "api_key_env", "clearance", "max_retries", "timeout",
                    "redact", "redact_max", "quality"}


@dataclass
class HarnessConfig:
    router: Router
    detector: Detector
    floor: Level = Level.PUBLIC
    provider_specs: dict[str, dict[str, Any]] = field(default_factory=dict)
    sandbox: dict[str, Any] = field(default_factory=dict)  # [sandbox] mode / network
    raw: dict[str, Any] = field(default_factory=dict)      # the whole parsed file


def _dataclass_kwargs(cls: type, spec: dict[str, Any]) -> dict[str, Any]:
    names = {f.name for f in fields(cls)}
    unknown = set(spec) - names - _CONNECTION_KEYS
    if unknown:
        raise ValueError(f"unknown option(s) for {cls.__name__}: {sorted(unknown)}")
    return {k: v for k, v in spec.items() if k in names}


def _client_opts(spec: dict[str, Any]) -> dict[str, Any]:
    """SDK client options: base_url, max_retries (429/5xx back off and retry), timeout (s)."""
    return {k: spec[k] for k in ("base_url", "max_retries", "timeout") if k in spec}


def build_provider(pid: str, spec: dict[str, Any], redactor: Redactor | None = None) -> Provider:
    provider = _build_raw_provider(pid, spec)
    quality = spec.get("quality")
    if quality is not None:
        if not 0 <= float(quality) <= 1:
            raise ValueError(f"provider {pid!r}: quality must be between 0 and 1 (e.g. an eval pass rate)")
        provider.quality = float(quality)  # type: ignore[attr-defined]
    if spec.get("redact"):
        provider = RedactingProvider(provider, redactor or Redactor(),
                                     Level.parse(spec.get("redact_max", "confidential")))
    return provider


def _build_raw_provider(pid: str, spec: dict[str, Any]) -> Provider:
    spec = dict(spec)
    if "preset" in spec:
        preset = PRESETS.get(spec["preset"])
        if preset is None:
            raise ValueError(f"unknown preset {spec['preset']!r}; choose from {sorted(PRESETS)}")
        spec = {**preset, **spec}
    kind = spec.get("type", "anthropic")
    clearance = Level.parse(spec.get("clearance", "internal"))

    if kind == "anthropic":
        import anthropic

        key = os.environ.get(spec["api_key_env"]) if "api_key_env" in spec else None
        opts: dict[str, Any] = {**({"api_key": key} if key else {}), **_client_opts(spec)}
        client = anthropic.Anthropic(**opts)
        return AnthropicProvider(client.beta.messages, AnthropicConfig(**_dataclass_kwargs(AnthropicConfig, spec)),
                                 id=pid, clearance=clearance)

    if kind == "openai":
        import openai

        if "model" not in spec:
            raise ValueError(f"provider {pid!r} needs a model")
        key = spec.get("api_key")
        if "api_key_env" in spec:
            key = os.environ.get(spec["api_key_env"])
            if not key:
                raise ValueError(f"provider {pid!r}: set the {spec['api_key_env']} environment variable")
        oa_client = openai.OpenAI(api_key=key or "none", **_client_opts(spec))
        return OpenAICompatProvider(oa_client, OpenAIConfig(**_dataclass_kwargs(OpenAIConfig, spec)),
                                    id=pid, clearance=clearance)

    raise ValueError(f"provider {pid!r}: unknown type {kind!r} (anthropic | openai)")


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> HarnessConfig:
    data: dict[str, Any] = {}
    if path and Path(path).exists():
        data = tomllib.loads(Path(path).read_text())
    specs: dict[str, dict[str, Any]] = data.get("providers") or {
        "claude": {"type": "anthropic", "clearance": "internal"}}
    for pid, extra in (overrides or {}).items():
        specs[pid] = {**specs.get(pid, {}), **extra}

    routing = data.get("routing", {})
    # `order` sets routing preference; providers it leaves out still load (last).
    order = list(routing.get("order", []))
    unknown = [pid for pid in order if pid not in specs]
    if unknown:
        raise ValueError(f"routing.order names unknown provider(s): {unknown}")
    order += [pid for pid in specs if pid not in order]

    sens = data.get("sensitivity", {})
    detector = Detector()
    for pattern, level in sens.get("paths", {}).items():
        detector.path_rules[pattern] = Level.parse(level)
    detector.allow.extend(sens.get("allow", []))

    redactor = Redactor(detector)  # one placeholder mapping per session, shared by all providers
    providers = [build_provider(pid, specs[pid], redactor) for pid in order]
    unknown_routing = set(routing) - {"default", "order", "strategy", "min_quality", "escalate"}
    if unknown_routing:
        raise ValueError(f"unknown [routing] key(s): {sorted(unknown_routing)}")
    router = Router(providers, default=routing.get("default"), strategy=routing.get("strategy", "preference"),
                    min_quality=float(routing.get("min_quality", 0.0)), escalate=routing.get("escalate", True))
    return HarnessConfig(router, detector, Level.parse(sens.get("floor", "public")), specs,
                         sandbox=data.get("sandbox", {}), raw=data)
