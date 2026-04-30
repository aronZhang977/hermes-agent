#!/usr/bin/env python3
"""OpenAI-compatible endpoint doctor.

Probe an endpoint's /models and /chat/completions behavior, then print
common root-cause hints for 401/403/404/429/5xx responses.

Examples:
    python scripts/openai-endpoint-doctor.py \
      --base-url https://example.com/v1 \
      --api-key sk-... \
      --model gpt-4o-mini

    python scripts/openai-endpoint-doctor.py \
      --config ~/.hermes/config.yaml \
      --provider sub2api-new \
      --model gpt-5.4
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib import error, request

try:
    import yaml
except Exception:  # pragma: no cover - optional import guard for portability
    yaml = None

OK = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"
WARN = "\033[93m!\033[0m"
BOLD = "\033[1m"
RESET = "\033[0m"


def mask_secret(value: str) -> str:
    if not value:
        return "(empty)"
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}{'*' * (len(value) - 8)}{value[-4:]}"


def section(title: str) -> None:
    print(f"\n{BOLD}{title}{RESET}")


def line(symbol: str, label: str, detail: str = "") -> None:
    print(f"  {symbol} {label}" + (f"  ({detail})" if detail else ""))


def trim_body(text: str, limit: int = 1200) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", help="OpenAI-compatible base URL, e.g. https://host/v1")
    parser.add_argument("--api-key", help="API key for the endpoint")
    parser.add_argument("--model", default="gpt-4o-mini", help="Model to probe with /chat/completions")
    parser.add_argument("--provider", help="Named provider in Hermes config.yaml")
    parser.add_argument(
        "--config",
        default=str(Path.home() / ".hermes" / "config.yaml"),
        help="Hermes config.yaml path (used with --provider or when base_url/api_key are omitted)",
    )
    parser.add_argument(
        "--browser-ua",
        action="store_true",
        help="Repeat /chat/completions with a browser-like User-Agent to detect WAF/client fingerprint blocking",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="HTTP timeout in seconds",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=8,
        help="max_tokens for the chat probe",
    )
    return parser.parse_args()


def _parse_simple_scalar(line: str) -> Optional[Tuple[str, str, int]]:
    match = re.match(r"^(\s*)([A-Za-z0-9_.-]+):\s*(.*?)\s*$", line)
    if not match:
        return None
    indent = len(match.group(1))
    key = match.group(2)
    value = match.group(3)
    if value.startswith(('"', "'")) and value.endswith(('"', "'")) and len(value) >= 2:
        value = value[1:-1]
    return key, value, indent



def _load_config_without_yaml(path: Path) -> Dict[str, Any]:
    root: Dict[str, Any] = {}
    lines = path.read_text().splitlines()

    current_top: Optional[str] = None
    current_provider_key: Optional[str] = None

    for raw in lines:
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        parsed = _parse_simple_scalar(raw)
        if not parsed:
            continue
        key, value, indent = parsed

        if indent == 0:
            current_top = key
            current_provider_key = None
            if value == "":
                if key == "providers":
                    root.setdefault("providers", {})
                else:
                    root.setdefault(key, {})
            else:
                root[key] = value
            continue

        if current_top == "model" and indent == 2:
            model = root.setdefault("model", {})
            if isinstance(model, dict):
                model[key] = value
            continue

        if current_top == "providers":
            providers = root.setdefault("providers", {})
            if not isinstance(providers, dict):
                continue
            if indent == 2 and value == "":
                current_provider_key = key
                providers.setdefault(current_provider_key, {})
                continue
            if indent == 4 and current_provider_key:
                entry = providers.setdefault(current_provider_key, {})
                if isinstance(entry, dict):
                    entry[key] = value
                continue

    return root



def load_yaml_config(path: str) -> Dict[str, Any]:
    cfg_path = Path(os.path.expanduser(path))
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")
    if yaml is None:
        data = _load_config_without_yaml(cfg_path)
    else:
        data = yaml.safe_load(cfg_path.read_text()) or {}
    if not isinstance(data, dict):
        raise RuntimeError(f"Unexpected config root type in {cfg_path}")
    return data


def resolve_from_config(cfg: Dict[str, Any], provider_name: Optional[str]) -> Tuple[str, str]:
    if provider_name:
        providers = cfg.get("providers")
        if not isinstance(providers, dict) or provider_name not in providers:
            raise RuntimeError(f"Provider {provider_name!r} not found in config providers")
        entry = providers[provider_name]
        if not isinstance(entry, dict):
            raise RuntimeError(f"Provider {provider_name!r} has invalid config shape")
        base_url = str(entry.get("api") or entry.get("url") or entry.get("base_url") or "").strip()
        api_key = str(entry.get("api_key") or "").strip()
        if not base_url or not api_key:
            raise RuntimeError(f"Provider {provider_name!r} is missing base_url/api_key")
        return base_url, api_key

    model_cfg = cfg.get("model")
    if not isinstance(model_cfg, dict):
        raise RuntimeError("config.yaml is missing model section")
    provider = str(model_cfg.get("provider") or "").strip()
    base_url = str(model_cfg.get("base_url") or "").strip()
    api_key = str(model_cfg.get("api_key") or "").strip()
    if base_url and api_key:
        return base_url, api_key

    providers = cfg.get("providers")
    if provider and isinstance(providers, dict):
        entry = providers.get(provider)
        if isinstance(entry, dict):
            base_url = str(entry.get("api") or entry.get("url") or entry.get("base_url") or base_url).strip()
            api_key = str(entry.get("api_key") or api_key).strip()
    if not base_url or not api_key:
        raise RuntimeError("Could not resolve base_url/api_key from config; pass --provider or direct flags")
    return base_url, api_key


def http_json(
    method: str,
    url: str,
    *,
    api_key: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float,
    user_agent: Optional[str] = None,
) -> Dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
    }
    if payload is not None:
        headers["Content-Type"] = "application/json"
    if user_agent:
        headers["User-Agent"] = user_agent
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = request.Request(url, data=data, headers=headers, method=method.upper())
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
            return {
                "ok": True,
                "status": getattr(resp, "status", 200),
                "headers": dict(resp.headers),
                "body": body,
            }
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        return {
            "ok": False,
            "status": exc.code,
            "headers": dict(exc.headers),
            "body": body,
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": None,
            "headers": {},
            "body": repr(exc),
        }


def print_response(label: str, result: Dict[str, Any]) -> None:
    status = result.get("status")
    ok = bool(result.get("ok"))
    symbol = OK if ok else FAIL
    line(symbol, label, f"HTTP {status}" if status is not None else "request failed")

    headers = result.get("headers") or {}
    interesting = {
        k: v for k, v in headers.items()
        if k.lower() in {
            "server",
            "cf-ray",
            "cf-cache-status",
            "content-type",
            "x-request-id",
            "www-authenticate",
        }
    }
    if interesting:
        print("    headers:", json.dumps(interesting, ensure_ascii=False))
    body = trim_body(str(result.get("body") or ""))
    if body:
        print("    body:", body.replace("\n", "\\n"))


def analyze(models_result: Dict[str, Any], chat_result: Dict[str, Any], browser_result: Optional[Dict[str, Any]]) -> list[str]:
    notes: list[str] = []

    def body_text(result: Dict[str, Any]) -> str:
        return str(result.get("body") or "")

    def server_text(result: Dict[str, Any]) -> str:
        headers = result.get("headers") or {}
        return str(headers.get("Server") or headers.get("server") or "")

    models_body = body_text(models_result)
    chat_body = body_text(chat_result)
    models_server = server_text(models_result).lower()
    chat_server = server_text(chat_result).lower()

    if models_result.get("status") == 401 or chat_result.get("status") == 401:
        notes.append("401 Unauthorized：大概率是 API key 无效、缺失，或 Authorization 头格式不对。")

    if models_result.get("status") == 404 or chat_result.get("status") == 404:
        notes.append("404 Not Found：常见于 base_url 错误、缺少 /v1，或 endpoint 不是 OpenAI 兼容 API 根路径。")

    if models_result.get("status") == 429 or chat_result.get("status") == 429:
        notes.append("429 Too Many Requests：是限流/配额问题，不是 Hermes 协议问题。")

    cf_block = False
    if (
        (models_result.get("status") == 403 and ("cloudflare" in models_server or "1010" in models_body))
        or (chat_result.get("status") == 403 and ("cloudflare" in chat_server or "1010" in chat_body))
    ):
        cf_block = True
        notes.append("403 + Cloudflare/1010：这是网关/WAF 拦截，通常不是模型参数本身的问题。")

    if models_result.get("status") == 403 and chat_result.get("status") == 403 and cf_block:
        notes.append("连 /models 都被 403：更像客户端指纹/IP/地区/防火墙策略拦截，而不是单个模型没有权限。")

    if browser_result is not None:
        base_status = chat_result.get("status")
        browser_status = browser_result.get("status")
        if base_status == 403 and browser_status not in (None, 403):
            notes.append("改成浏览器 User-Agent 后状态变化：高度怀疑 endpoint 在做 User-Agent / client fingerprint 风控。")
        elif base_status == browser_status == 403:
            notes.append("浏览器 User-Agent 也还是 403：更像 IP/地区/账号级封禁，单改 UA 不够。")

    if chat_result.get("status") == 400:
        lowered = chat_body.lower()
        if any(token in lowered for token in ("model", "not found", "does not exist", "unsupported")):
            notes.append("400 Bad Request 且 body 提到 model/unsupported：模型名不被该 endpoint 支持。")
        else:
            notes.append("400 Bad Request：通常是请求体字段不兼容，比如 model、messages、reasoning、max_tokens。")

    if chat_result.get("status") in {500, 502, 503, 504}:
        notes.append("5xx：服务端/上游不稳定，链路通了，但 provider 自己不可用。")

    if not notes:
        notes.append("未命中已知模式：请检查原始响应头/body，并对照 provider 文档确认模型名与 API 路径。")

    return notes


def main() -> int:
    args = parse_args()

    try:
        base_url = (args.base_url or "").strip()
        api_key = (args.api_key or "").strip()
        if not base_url or not api_key:
            cfg = load_yaml_config(args.config)
            cfg_base, cfg_key = resolve_from_config(cfg, args.provider)
            base_url = base_url or cfg_base
            api_key = api_key or cfg_key
        base_url = base_url.rstrip("/")
    except Exception as exc:
        section("Configuration")
        line(FAIL, "Resolve endpoint config", str(exc))
        return 2

    section("Resolved Target")
    line(OK, "Base URL", base_url)
    line(OK, "API key", mask_secret(api_key))
    line(OK, "Probe model", args.model)

    models_url = base_url + "/models"
    chat_url = base_url + "/chat/completions"
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": "Say ok"}],
        "max_tokens": args.max_tokens,
    }

    section("HTTP Probes")
    models_result = http_json("GET", models_url, api_key=api_key, timeout=args.timeout)
    print_response("GET /models", models_result)

    chat_result = http_json("POST", chat_url, api_key=api_key, payload=payload, timeout=args.timeout)
    print_response("POST /chat/completions", chat_result)

    browser_result = None
    if args.browser_ua:
        browser_result = http_json(
            "POST",
            chat_url,
            api_key=api_key,
            payload=payload,
            timeout=args.timeout,
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
        )
        print_response("POST /chat/completions (browser UA)", browser_result)

    section("Likely Diagnosis")
    notes = analyze(models_result, chat_result, browser_result)
    for note in notes:
        line(WARN, note)

    if models_result.get("ok") and chat_result.get("ok"):
        section("Summary")
        line(OK, "Endpoint looks reachable and OpenAI-compatible for this probe")
        return 0

    section("Summary")
    line(WARN, "Endpoint probe found issues; see diagnosis above")
    return 1


if __name__ == "__main__":
    sys.exit(main())
