"""Small security helpers shared by runtime-facing HTTP surfaces."""

from __future__ import annotations

import copy
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
import secrets
import socket
import threading
from urllib.parse import urlparse

_log = logging.getLogger(__name__)
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
_OWNER_TOKEN_LOCK = threading.RLock()
# A Telegram bot's token stands in every URL it is used with: /bot<id>:<secret>/… and /file/bot<id>:<secret>/….
_BOT_TOKEN = re.compile(r"(api\.telegram\.org/(?:file/)?bot|/bot(?=\d+(?::|%3A)))[^/\s\"'<>]+", re.IGNORECASE)


def hide_bot_tokens(text: str) -> str:
    """The text, without the token in any Telegram bot URL it holds."""
    return _BOT_TOKEN.sub(r"\1[redacted]", text)


class _BotTokenFilter(logging.Filter):
    """Rewrites a finished log line that holds such a URL."""

    def filter(self, record: logging.LogRecord) -> bool:
        line = record.getMessage()
        hidden = hide_bot_tokens(line)
        if hidden != line:
            record.msg, record.args = hidden, ()
        return True


_BOT_TOKEN_FILTER = _BotTokenFilter()


def hide_bot_tokens_in_logs() -> None:
    """Keep bot tokens out of what ``httpx`` logs, which is the URL of every request.

    Whoever talks to Telegram calls this first. Calling it again changes nothing.
    """
    logging.getLogger("httpx").addFilter(_BOT_TOKEN_FILTER)


def generate_owner_token() -> str:
    """Generate a strong random bearer token for the owner area."""
    return secrets.token_urlsafe(32)


def tokens_equal(supplied: str, expected: str) -> bool:
    """Constant-time token comparison over UTF-8 bytes (safe for non-ASCII strings)."""
    return secrets.compare_digest(
        supplied.encode("utf-8", errors="surrogatepass"),
        expected.encode("utf-8", errors="surrogatepass"),
    )


def looks_unconfigured(config) -> bool:
    """True when the runtime configuration is still the untouched default."""
    return (
        getattr(config, "llm_backend", "auto") == "auto"
        and not str(getattr(config, "llm_base_url", "") or "").strip()
        and not str(getattr(config, "llm_model", "") or "").strip()
        and not getattr(config, "llm_api_key", "")
        and not getattr(config, "telegram_token", "")
        and not getattr(config, "api_key", "")
        and not getattr(config, "shell_tool_enabled", False)
    )


def character_living_or_lived(data_dir: str, *, workspace: str | Path | None = None) -> bool:
    """True when a character is living or has lived (including archived) in ``data_dir``."""
    from runtime.character_archive import is_living, list_archives

    return bool(is_living(data_dir, workspace=workspace) or list_archives(data_dir))


def is_setup_completed(data_dir: str) -> bool:
    """True when first-run setup has been recorded complete in ``<data_dir>/admin_state.json``."""
    path = os.path.join(data_dir, "admin_state.json")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):  # missing, unreadable, not JSON or not text (Round H2)
        return False
    return bool(isinstance(data, dict) and data.get("setup_completed"))


def should_generate_owner_token_on_start(config) -> bool:
    """True when an install without an owner token should generate one on start.

    Generates a token when setup is marked complete, a character is living or
    has lived, or the configuration is no longer the untouched default.
    """
    if str(getattr(config, "owner_token", "") or "").strip():
        return False
    data_dir = str(getattr(config, "data_dir", "") or "")
    workspace = getattr(config, "resolved_tools_workspace", None)
    return (
        is_setup_completed(data_dir)
        or character_living_or_lived(data_dir, workspace=workspace)
        or not looks_unconfigured(config)
    )


def ensure_owner_token(
    config,
    config_path: str,
    *,
    setup_required: bool | None = None,
    logger: logging.Logger | None = None,
) -> bool:
    """Generate and persist ``owner_token`` when an install has none and needs one.

    Returns True when a token was generated and written to ``config_path``.
    If writing fails with ``OSError``, logs a clear error naming the file
    (never the token), leaves ``config.owner_token`` unchanged, and returns False.
    Never logs the token itself.
    """
    with _OWNER_TOKEN_LOCK:
        if str(getattr(config, "owner_token", "") or "").strip():
            return False
        if setup_required is None:
            if not should_generate_owner_token_on_start(config):
                return False
        elif setup_required:
            return False

        resolved_path = str(Path(config_path).expanduser().resolve())
        candidate = generate_owner_token()
        staged = copy.copy(config)
        staged.owner_token = candidate
        try:
            staged.write_yaml(resolved_path)
        except OSError as exc:
            safe_err = str(exc).replace(candidate, "[redacted]")
            (logger or _log).error(
                "Could not save generated owner_token to %s: %s",
                resolved_path,
                safe_err,
            )
            return False

        config.owner_token = candidate
        (logger or _log).warning(
            "Generated an owner token and saved it under owner_token in %s",
            resolved_path,
        )
        return True


def is_loopback_host(host: str) -> bool:
    """Return true for hosts that bind/connect only to the local machine."""
    value = (host or "").strip().strip("[]").lower()
    if value in _LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(value).is_loopback
    except ValueError:
        return False


def public_bind_requires_auth(host: str, api_key: str) -> bool:
    """True when a bind host can be reached off-machine and auth is empty."""
    return not is_loopback_host(host) and not bool(api_key)


def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """True for address categories the SSRF guard rejects by default."""
    return (
        ip.is_loopback
        or ip.is_link_local
        or ip.is_private
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _resolve_hostname(host: str, port: int) -> list[str]:
    """Resolve ``host`` to every A/AAAA address string, or raise ValueError.

    Uses the system resolver via ``socket.getaddrinfo``. There is no
    per-call timeout knob on getaddrinfo; we deliberately rely on the
    system resolver's own timeout (typically a few seconds per configured
    nameserver) rather than installing global socket timeouts or threads —
    the simplest correct option for a synchronous validation helper.
    """
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:  # gaierror is a subclass of OSError
        raise ValueError(f"could not resolve URL host {host!r}: {exc}") from exc
    # sockaddr is (addr, port[, flowinfo, scope_id]); strip any IPv6 zone
    # suffix ("fe80::1%eth0") so ipaddress can parse the literal.
    addresses = [info[4][0].split("%", 1)[0] for info in infos]
    if not addresses:
        raise ValueError(f"could not resolve URL host {host!r}: no addresses")
    return addresses


def validate_http_url(
    url: str,
    *,
    allow_loopback: bool = False,
    allow_private_env: str = "",
) -> str:
    """Validate an outbound HTTP(S) URL before server-side requests.

    The guard blocks SSRF targets by default: local hostnames, literal
    private/link-local/reserved IPs, and — for non-literal hostnames —
    any DNS resolution (A and AAAA) that lands on such an address. Every
    resolved address must pass the policy; a single private/loopback record
    rejects the URL, and a hostname that fails to resolve is rejected
    (an unresolvable target cannot be validated). Operators can opt into
    private address targets for trusted deployments by setting the
    environment variable named by ``allow_private_env``; that opt-in
    permits every address category, so DNS resolution is skipped for it.
    ``allow_loopback`` permits loopback targets only (``localhost``,
    127.0.0.0/8, ``::1``), e.g. for local LLM backends such as ollama.

    Known limitation (TOCTOU / DNS rebinding): the hostname is resolved at
    validation time, while the subsequent HTTP request resolves it again at
    connect time. An attacker-controlled nameserver with a short TTL can
    answer with a public address here and a private one for the actual
    request. Closing that window requires pinning the validated IP into the
    transport (a custom requests adapter that connects to the IP while
    preserving the Host header and TLS SNI); requests does not make that
    easy, so this guard documents the residual risk instead of
    half-implementing pinning. Defense in depth (no metadata-service
    credentials, egress firewalling) should back this check.
    """
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("URL must use http or https")
    if not parsed.hostname:
        raise ValueError("URL must include a hostname")

    host = parsed.hostname.strip("[]").lower()
    if host == "localhost":
        if not allow_loopback:
            raise ValueError("URL host is local-only")
        return parsed.geturl()

    private_allowed = bool(allow_private_env and os.environ.get(allow_private_env))
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None

    if ip is not None:
        if ip.is_loopback and allow_loopback:
            return parsed.geturl()
        if _is_blocked_ip(ip) and not private_allowed:
            raise ValueError("URL host resolves to a blocked local or private address")
        return parsed.geturl()

    # Non-literal hostname: with the private opt-in every address category
    # is permitted anyway, so resolution would add nothing but latency.
    if private_allowed:
        return parsed.geturl()

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    for address in _resolve_hostname(host, port):
        try:
            resolved = ipaddress.ip_address(address)
        except ValueError as exc:
            raise ValueError(
                f"could not validate resolved address {address!r} for host {host!r}"
            ) from exc
        if resolved.is_loopback and allow_loopback:
            continue
        if _is_blocked_ip(resolved):
            raise ValueError(
                "URL host resolves to a blocked local or private address"
            )
    return parsed.geturl()
