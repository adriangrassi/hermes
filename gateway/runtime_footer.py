"""Gateway runtime-metadata footer.

Renders a compact footer showing runtime state (model, context %, cwd) and
appends it to the FINAL message of an agent turn when enabled.  Off by default
to keep replies minimal.

Config (``~/.hermes/config.yaml``)::

    display:
      runtime_footer:
        enabled: true                       # off by default
        fields: [model, context_pct, cwd]   # order shown; drop any to hide
        # also available: context_compare, tok_s, tok_s_session_avg, tok_s_lifetime_avg

Per-platform overrides live under ``display.platforms.<platform>.runtime_footer``.
Users can toggle the global setting with ``/footer on|off`` from both the CLI
and any gateway platform.

The footer is appended to the final response text in ``gateway/run.py`` right
before returning the response to the adapter send path — so it only lands on
the final message a user sees, not on tool-progress updates or streaming
partials.  (NOTE: an earlier version of this docstring described a separate
``send_trailing_footer()`` path for streaming — no such function exists in
the codebase; ``gateway/run.py`` has exactly one footer-injection site. See
H-1 investigation.)

``tok_s`` / ``tok_s_session_avg`` / ``tok_s_lifetime_avg`` measure
decode-only throughput (first streamed token to end of turn), not
completion_tokens / total-call-time — prefill/TTFT is excluded (H-1).
"""

from __future__ import annotations

import json
import os
from typing import Any, Iterable, Optional

_DEFAULT_FIELDS: tuple[str, ...] = ("model", "context_pct", "cwd")
_SEP = " · "


def _lifetime_stats_path():
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "lifetime_tok_stats.json"


def _update_and_read_lifetime_toks(tokens: int, seconds: float) -> tuple[int, float]:
    """Add this turn's (tokens, seconds) to the persisted lifetime totals and
    return the new totals.  Best-effort: a stats read/write failure should
    never break a reply, so any error just falls back to this turn's numbers.

    LEGACY (wall-clock, includes prefill/TTFT). No longer called from
    ``format_runtime_footer`` — superseded by
    ``_update_and_read_lifetime_decode_toks`` (decode-only, see H-1). Kept
    as-is, along with the ``tokens``/``seconds`` keys it maintains in the
    stats file, so historical data isn't lost or silently repurposed.
    """
    path = _lifetime_stats_path()
    total_tokens, total_seconds = 0, 0.0
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        total_tokens = int(data.get("tokens", 0))
        total_seconds = float(data.get("seconds", 0.0))
    except Exception:
        pass
    total_tokens += max(0, int(tokens))
    total_seconds += max(0.0, float(seconds))
    try:
        tmp = str(path) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"tokens": total_tokens, "seconds": total_seconds}, f)
        os.replace(tmp, path)
    except Exception:
        pass
    return total_tokens, total_seconds


def _update_and_read_lifetime_decode_toks(tokens: int, decode_seconds: float) -> tuple[int, float]:
    """Add this turn's (tokens, decode_seconds) to the persisted lifetime
    decode-only totals and return the new totals.

    Stored under separate ``decode_tokens``/``decode_seconds`` keys in the
    same stats file as the legacy wall-clock totals (``tokens``/``seconds``,
    see ``_update_and_read_lifetime_toks``) — those legacy keys are read
    back and re-written untouched so this starts a fresh decode-only series
    without clobbering history. Best-effort: a stats read/write failure
    should never break a reply.
    """
    path = _lifetime_stats_path()
    data: dict = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}
    total_tokens = int(data.get("decode_tokens", 0) or 0)
    total_seconds = float(data.get("decode_seconds", 0.0) or 0.0)
    total_tokens += max(0, int(tokens))
    total_seconds += max(0.0, float(decode_seconds))
    data["decode_tokens"] = total_tokens
    data["decode_seconds"] = total_seconds
    try:
        tmp = str(path) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except Exception:
        pass
    return total_tokens, total_seconds


def _home_relative_cwd(cwd: str) -> str:
    """Return *cwd* with ``$HOME`` collapsed to ``~``.  Empty string if unset."""
    if not cwd:
        return ""
    try:
        home = os.path.expanduser("~")
        p = os.path.abspath(cwd)
        if home and (p == home or p.startswith(home + os.sep)):
            return "~" + p[len(home):]
        return p
    except Exception:
        return cwd


def _model_short(model: Optional[str]) -> str:
    """Drop ``vendor/`` prefix for readability (``openai/gpt-5.4`` → ``gpt-5.4``)."""
    if not model:
        return ""
    return model.rsplit("/", 1)[-1]


def resolve_footer_config(
    user_config: dict[str, Any] | None,
    platform_key: str | None = None,
) -> dict[str, Any]:
    """Resolve effective runtime-footer config for *platform_key*.

    Merge order (later wins):
        1. Built-in defaults (enabled=False)
        2. ``display.runtime_footer``
        3. ``display.platforms.<platform_key>.runtime_footer``
    """
    resolved = {"enabled": False, "fields": list(_DEFAULT_FIELDS)}
    cfg = (user_config or {}).get("display") or {}

    global_cfg = cfg.get("runtime_footer")
    if isinstance(global_cfg, dict):
        if "enabled" in global_cfg:
            resolved["enabled"] = bool(global_cfg.get("enabled"))
        if isinstance(global_cfg.get("fields"), list) and global_cfg["fields"]:
            resolved["fields"] = [str(f) for f in global_cfg["fields"]]

    if platform_key:
        platforms = cfg.get("platforms") or {}
        plat_cfg = platforms.get(platform_key)
        if isinstance(plat_cfg, dict):
            plat_footer = plat_cfg.get("runtime_footer")
            if isinstance(plat_footer, dict):
                if "enabled" in plat_footer:
                    resolved["enabled"] = bool(plat_footer.get("enabled"))
                if isinstance(plat_footer.get("fields"), list) and plat_footer["fields"]:
                    resolved["fields"] = [str(f) for f in plat_footer["fields"]]

    return resolved


def _fmt_k(n: int) -> str:
    """Compact token count: 14200 -> '14.2k', 512 -> '512'."""
    return f"{n / 1000:.1f}k" if n >= 1000 else str(int(n))


def format_runtime_footer(
    *,
    model: Optional[str],
    context_tokens: int,
    context_length: Optional[int],
    cwd: Optional[str] = None,
    logical_tokens: int = 0,
    last_completion_tokens: int = 0,
    last_api_duration: float = 0.0,
    last_decode_duration: float = 0.0,
    session_completion_tokens: int = 0,
    session_completion_seconds: float = 0.0,
    session_decode_seconds: float = 0.0,
    fields: Iterable[str] = _DEFAULT_FIELDS,
) -> str:
    """Render the footer line, or return "" if no fields have data.

    Fields are skipped silently when their underlying data is missing — a
    partially-populated footer is better than a line with ``?%`` or empty slots.

    ``tok_s`` / ``tok_s_session_avg`` / ``tok_s_lifetime_avg`` measure
    decode-only speed (``last_decode_duration`` / ``session_decode_seconds``
    — wall time from first streamed token to end of turn), excluding
    prefill/TTFT (see H-1).  ``last_api_duration`` / ``session_completion_seconds``
    (whole-call wall time) are still accepted for back-compat but no longer
    drive these fields.
    """
    parts: list[str] = []
    for field in fields:
        if field == "model":
            m = _model_short(model)
            if m:
                parts.append(m)
        elif field == "context_pct":
            if context_length and context_length > 0 and context_tokens >= 0:
                pct = max(0, min(100, round((context_tokens / context_length) * 100)))
                parts.append(f"{pct}%")
        elif field == "context_compare":
            # "thinks vs actual": Hermes's own estimate of the outgoing request
            # (logical_tokens, pre-proxy) next to the real server-reported count
            # (context_tokens = last_prompt_tokens, post-proxy compression).
            if logical_tokens and logical_tokens > 0 and context_tokens and context_tokens > 0:
                saved = max(0, round((1 - context_tokens / logical_tokens) * 100))
                parts.append(f"ctx Hermes {_fmt_k(logical_tokens)} → GPU {_fmt_k(context_tokens)} (-{saved}%)")
            elif context_tokens and context_tokens > 0:
                parts.append(f"GPU {_fmt_k(context_tokens)}")
            elif logical_tokens and logical_tokens > 0:
                parts.append(f"Hermes {_fmt_k(logical_tokens)}")
        elif field == "cwd":
            rel = _home_relative_cwd(cwd or os.environ.get("TERMINAL_CWD", ""))
            if rel:
                parts.append(rel)
        elif field == "tok_s":
            if last_completion_tokens > 0 and last_decode_duration > 0:
                parts.append(f"{last_completion_tokens / last_decode_duration:.1f}t/s")
        elif field == "tok_s_session_avg":
            if session_completion_tokens > 0 and session_decode_seconds > 0:
                parts.append(f"sess {session_completion_tokens / session_decode_seconds:.1f}")
        elif field == "tok_s_lifetime_avg":
            if last_completion_tokens > 0 and last_decode_duration > 0:
                life_tokens, life_seconds = _update_and_read_lifetime_decode_toks(last_completion_tokens, last_decode_duration)
                if life_tokens > 0 and life_seconds > 0:
                    parts.append(f"life {life_tokens / life_seconds:.1f}")
        # Unknown field names are silently ignored.

    if not parts:
        return ""
    return _SEP.join(parts)


def build_footer_line(
    *,
    user_config: dict[str, Any] | None,
    platform_key: str | None,
    model: Optional[str],
    context_tokens: int,
    context_length: Optional[int],
    cwd: Optional[str] = None,
    logical_tokens: int = 0,
    last_completion_tokens: int = 0,
    last_api_duration: float = 0.0,
    last_decode_duration: float = 0.0,
    session_completion_tokens: int = 0,
    session_completion_seconds: float = 0.0,
    session_decode_seconds: float = 0.0,
) -> str:
    """Top-level entry point used by gateway/run.py.

    Returns the footer text (empty string when disabled or no data).  Callers
    append this to the final response themselves, preserving a single blank
    line of separation.
    """
    cfg = resolve_footer_config(user_config, platform_key)
    if not cfg.get("enabled"):
        return ""
    return format_runtime_footer(
        model=model,
        context_tokens=context_tokens,
        context_length=context_length,
        cwd=cwd,
        logical_tokens=logical_tokens,
        last_completion_tokens=last_completion_tokens,
        last_api_duration=last_api_duration,
        last_decode_duration=last_decode_duration,
        session_completion_tokens=session_completion_tokens,
        session_completion_seconds=session_completion_seconds,
        session_decode_seconds=session_decode_seconds,
        fields=cfg.get("fields") or _DEFAULT_FIELDS,
    )
