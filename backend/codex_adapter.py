"""Codex CLI adapter — `codex exec --json` events + thread resume.

This plugin owns ``codex exec resume <id>``. Core only stores the thread
id this adapter returns and passes it back on the next turn.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import shlex
import signal
import subprocess
import tempfile
import threading
import time
import tomllib
from pathlib import Path
from typing import Any, Callable

try:
    from backend.plugin_api import base as _coding_base
except ImportError:  # app older than backend.plugin_api
    from backend.agent.coding_agents import base as _coding_base
try:
    from backend.plugin_api import CodingAgentCapabilities, CodingAgentInfo, CodingAgentLaunchResult
except ImportError:  # app older than backend.plugin_api
    from backend.agent.coding_agents.base import (
        CodingAgentCapabilities,
        CodingAgentInfo,
        CodingAgentLaunchResult,
    )
try:
    from backend.plugin_api import finalize_cli_turn, truncate_tool_result
except ImportError:  # app older than backend.plugin_api
    from backend.agent.coding_agents.cli_shared import finalize_cli_turn, truncate_tool_result
try:
    from backend.plugin_api import run_streaming_process
except ImportError:  # app older than backend.plugin_api
    from backend.agent.coding_agents.proc_exec import run_streaming_process
try:
    from backend.plugin_api import coding_agent_cfg
except ImportError:  # app older than backend.plugin_api
    from backend.agent.coding_agents.settings_helpers import coding_agent_cfg


def _legacy_normalize_mode(mode: str | None = "agent") -> str:
    if mode is None or mode == "":
        return "agent"
    if isinstance(mode, str) and mode.strip().lower() in ("ask", "plan", "agent"):
        return mode.strip().lower()
    raise ValueError("Invalid coding-agent mode")


# App 1.2.361 predates mode fields. Inspect the actual constructors; never retry
# a failed constructor or hide an unrelated import/initialization error.
normalize_coding_mode = getattr(_coding_base, "normalize_coding_mode", _legacy_normalize_mode)
_CAPABILITY_PARAMETERS = inspect.signature(CodingAgentCapabilities).parameters
_RESULT_PARAMETERS = inspect.signature(CodingAgentLaunchResult).parameters
# Codex in its own process group so Stop's CTRL_BREAK reaches it alone; older cores lack it.
_PROCESS_GROUP = (
    {"new_process_group": True}
    if "new_process_group" in inspect.signature(run_streaming_process).parameters else {}
)
_HOST_MODE_CONTRACT = (
    hasattr(_coding_base, "normalize_coding_mode")
    and "supported_modes" in _CAPABILITY_PARAMETERS
    and {"requested_mode", "effective_mode"} <= _RESULT_PARAMETERS.keys()
)

# Published hosts without the shared mode gate stay Agent-only.
try:
    try:
        from backend.plugin_api import _calling_mode as _shared_calling_mode
    except ImportError:  # app older than backend.plugin_api
        from backend.bridge.shared_mcp import _calling_mode as _shared_calling_mode
except ImportError:
    _shared_calling_mode = None
_HOST_MODE_CONTRACT = _HOST_MODE_CONTRACT and callable(_shared_calling_mode)


def _launch_result(**kwargs: Any) -> CodingAgentLaunchResult:
    for key in ("requested_mode", "effective_mode"):
        if key not in _RESULT_PARAMETERS:
            kwargs.pop(key, None)
    return CodingAgentLaunchResult(**kwargs)

_CODEX_INSTALL_PS = r"irm https://chatgpt.com/codex/install.ps1 | iex"
_CODEX_INSTALL_NPM = "npm install -g @openai/codex"

# Last resort when ~/.codex/models_cache.json is missing (fresh CLI install): Auto
# only, so the picker never offers a model the account may not have. Live picker rows
# come from that cache / `codex debug models` — ChatGPT login, no API key.
_CODEX_FALLBACK_MODELS: tuple[tuple[str, str], ...] = (("auto", "Auto"),)


def _is_codex_auto_model(model: str) -> bool:
    return (model or "").strip().lower() in ("", "auto", "default")


def normalize_codex_model(model: str) -> str:
    mid = (model or "").strip()
    return "auto" if _is_codex_auto_model(mid) else mid


def _codex_row(model_id: str, name: str, **extra: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": model_id,
        "name": name or model_id,
        "provider": "Codex",
        "supports_tools": True,
    }
    row.update(extra)
    if row.get("thinking_menu") is None:
        try:
            from .openai_provider import thinking_menu
        except ImportError:
            from openai_provider import thinking_menu

        menu = thinking_menu(model_id)
        if menu:
            row["thinking_menu"] = menu
            row.setdefault("supports_thinking_effort", True)
    return row


_EFFORT_LABELS = {"minimal": "Minimal", "low": "Low", "medium": "Med", "high": "High", "xhigh": "Extra", "max": "Max"}


def catalog_thinking_menu(item: dict[str, Any]) -> dict[str, Any] | None:
    """The effort slider Codex itself offers for this model (``supported_reasoning_levels``)."""
    levels: list[dict[str, Any]] = [
        {"id": "off", "label": "Off", "thinking_tokens": 0, "hint": "Codex's default effort for this model"}
    ]
    for level in item.get("supported_reasoning_levels") or []:
        effort = str((level.get("effort") if isinstance(level, dict) else level) or "").strip().lower()
        if not effort.isalpha() or any(effort == known["id"] for known in levels):
            continue
        hint = str(level.get("description") or "").strip() if isinstance(level, dict) else ""
        levels.append({"id": effort, "label": _EFFORT_LABELS.get(effort, effort.title()), "thinking_tokens": None,
                       "hint": hint or f"model_reasoning_effort={effort}, no token cap"})
    return {"lo": "Faster", "hi": "Smarter", "levels": levels} if len(levels) > 1 else None


def supported_effort(model: str, effort: str) -> str:
    """The effort to ask Codex for: one the model lists, else "" (Codex's own default).
    A model outside the catalog (Auto, no cache yet) takes the three every model has."""
    row = next((r for r in _read_codex_cli_catalog() or [] if r.get("id") == model), None)
    menu = (row or {}).get("thinking_menu") or {}
    known = [str(level.get("id")) for level in menu.get("levels") or []] or ["low", "medium", "high"]
    return effort if effort != "off" and effort in known else ""


def _codex_fallback_rows() -> list[dict[str, Any]]:
    return [_codex_row(mid, name) for mid, name in _CODEX_FALLBACK_MODELS]


_model_fetch_inflight = False
# Codex refetches its own cache after 5 minutes, but only when Codex runs. Ducky re-reads
# the file on every detect, so a cache from before a new model or a plan upgrade stayed
# in the picker until the person ran a Codex chat.
_CATALOG_STALE_S = 300.0
_last_fetch_at = float("-inf")
# OpenAI hides a model from CLIs older than its minimal_client_version (gpt-6.3-astra:
# 0.177.0). The CLI was updated only when this plugin's version changed, so a CLI release
# between plugin releases never reached the picker. Checked once a day.
_CLI_RECHECK_S = 24 * 3600.0
_cli_checked_at = float("-inf")


def _codex_catalog_path() -> Path:
    return _codex_home() / "models_cache.json"


def parse_codex_catalog(data: Any) -> list[dict[str, Any]]:
    """Visible Codex CLI models from `models_cache.json` / `codex debug models` JSON."""
    items: list[Any] = []
    if isinstance(data, dict):
        raw = data.get("models")
        if isinstance(raw, list):
            items = raw
    elif isinstance(data, list):
        items = data
    parsed: list[tuple[int, dict[str, Any]]] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        slug = str(item.get("slug") or item.get("id") or "").strip()
        if not slug or slug in seen:
            continue
        vis = str(item.get("visibility") or "list").strip().lower()
        if vis not in ("list", "listed", "visible", ""):
            continue
        seen.add(slug)
        mods = item.get("input_modalities")
        extra: dict[str, Any] = {
            "supports_tools": True,
            "supports_vision": isinstance(mods, list)
            and any(str(x).lower() == "image" for x in mods),
            "supports_web_search": bool(item.get("supports_search_tool")),
        }
        menu = catalog_thinking_menu(item)
        if menu:
            extra.update(thinking_menu=menu, supports_thinking_effort=True)
        ctx = item.get("context_window") or item.get("max_context_window")
        try:
            if ctx:
                extra["context_limit"] = int(ctx)
        except (TypeError, ValueError):
            pass
        name = str(item.get("display_name") or item.get("name") or slug)
        try:
            order = int(item.get("priority"))
        except (TypeError, ValueError):
            order = 9999
        parsed.append((order, _codex_row(slug, name, **extra)))
    parsed.sort(key=lambda t: (t[0], t[1]["id"]))
    return [row for _, row in parsed]


def _read_codex_cli_catalog() -> list[dict[str, Any]] | None:
    try:
        data = json.loads(_codex_catalog_path().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    rows = parse_codex_catalog(data)
    return rows or None


def _catalog_is_stale() -> bool:
    try:
        return time.time() - _codex_catalog_path().stat().st_mtime > _CATALOG_STALE_S
    except OSError:
        return True


def _refresh_cli_catalog_in_background() -> None:
    """Ask the installed CLI for the ChatGPT-login catalog. Never blocks detect().

    At most once per TTL: offline, the file stays old and every detect would retry."""
    global _model_fetch_inflight, _last_fetch_at
    now = time.monotonic()
    if _model_fetch_inflight or now - _last_fetch_at < _CATALOG_STALE_S:
        return
    _model_fetch_inflight = True
    _last_fetch_at = now

    def _run() -> None:
        global _model_fetch_inflight
        try:
            from .cli_update import _run as run_cli
            from .cli_update import read_stamp, resolve_bin, update_cli

            global _cli_checked_at
            # No stamp: the plugin-load update owns the first install.
            updated_at = float(read_stamp().get("updated_at") or 0)
            if (updated_at and time.time() - updated_at > _CLI_RECHECK_S and now - _cli_checked_at > _CLI_RECHECK_S
                    and not os.environ.get("PYTEST_CURRENT_TEST")):
                _cli_checked_at = now
                update_cli("")  # refuses by itself in sandboxed builds
            binary = resolve_bin()
            if binary:
                run_cli([binary, "debug", "models"], timeout_s=30)
            try:
                from backend.plugin_api import invalidate_detect_cache, kick_detect_refresh
            except ImportError:  # app older than backend.plugin_api
                from backend.agent.coding_agents.base import invalidate_detect_cache, kick_detect_refresh

            invalidate_detect_cache()
            kick_detect_refresh()
        except Exception:
            pass
        finally:
            _model_fetch_inflight = False

    threading.Thread(target=_run, daemon=True, name="codex-model-fetch").start()


def _codex_model_rows() -> list[dict[str, Any]]:
    """Picker rows from the Codex CLI catalog (ChatGPT login, no API key)."""
    catalog = _read_codex_cli_catalog()
    if not catalog or _catalog_is_stale():
        _refresh_cli_catalog_in_background()
    if not catalog:
        return _codex_fallback_rows()
    rows: list[dict[str, Any]] = [_codex_row("auto", "Auto")]
    seen = {"auto"}
    for row in catalog:
        mid = str(row.get("id") or "").strip()
        if not mid or mid in seen:
            continue
        seen.add(mid)
        rows.append(row)
    return rows


def _offered_models(data: Any = None) -> list[str]:
    """Model ids Codex lists for this account: the cached catalog, or ``data`` when given."""
    rows = parse_codex_catalog(data) if data is not None else _read_codex_cli_catalog() or []
    return [str(row["id"]) for row in rows]


def _fresh_offered_models(binary: str) -> list[str]:
    """The account's list straight from the CLI; `codex debug models` refetches a stale cache."""
    from .cli_update import _run as run_cli

    try:
        proc = run_cli([binary, "debug", "models"], timeout_s=30)
        return _offered_models(json.loads(proc.stdout or "")) if proc.returncode == 0 else []
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def _refresh_model_picker() -> None:
    """The picker re-reads the catalog now, not when its 10-minute detect cache expires."""
    try:
        try:
            from backend.plugin_api import invalidate_detect_cache, kick_detect_refresh
        except ImportError:  # app older than backend.plugin_api
            from backend.agent.coding_agents.base import invalidate_detect_cache, kick_detect_refresh

        invalidate_detect_cache()
        kick_detect_refresh()
    except Exception:
        pass


_UNAVAILABLE_MODEL = "This model isn't available for your ChatGPT account"


def unavailable_model_error(model: str, offered: list[str]) -> str:
    text = f"{_UNAVAILABLE_MODEL}: {model}."
    if offered:
        return text + f" Codex offers {', '.join(offered)}. Pick one of those for this chat."
    return text + " Pick another model for this chat."


def model_unavailable_error(model: str, binary: str) -> str:
    """A chat or default model Codex no longer lists for this account, caught before the turn.

    ``models_cache.json`` is the list as of Codex's last run. A model missing from it is
    checked against a fresh list, so a stale cache never blocks a model the account has.
    """
    if _is_codex_auto_model(model):
        return ""
    cached = _offered_models()
    if not cached or model in cached:
        return ""
    fresh = _fresh_offered_models(binary)
    if not fresh or model in fresh:
        return ""
    _refresh_model_picker()
    return unavailable_model_error(model, fresh)


_UNSUPPORTED_MODEL_RE = re.compile(
    r"the '([^']+)' model is not supported when using codex with a chatgpt account", re.I
)
_HTTP_STATUS_PREFIX_RE = re.compile(r"^unexpected status \d+[^:{]*:\s*", re.I)


def _error_body_message(data: Any) -> str:
    if not isinstance(data, dict):
        return ""
    err = data.get("error")
    if isinstance(err, dict):
        err = err.get("message")
    found = err if isinstance(err, str) else data.get("message") or data.get("detail")
    return found.strip() if isinstance(found, str) else ""


def codex_error_text(raw: str) -> str:
    """The readable part of a Codex error event.

    Codex passes OpenAI's error body on as the message, e.g.
    ``{"type":"error","status":400,"error":{"message":"The 'gpt-6.1-sol' model is not
    supported when using Codex with a ChatGPT account."}}`` (older CLIs prefix it with
    ``unexpected status 400 Bad Request:``). The chat shows the message inside.
    """
    text = str(raw or "").strip()
    for _ in range(3):  # a body can carry another body as its message
        body = _HTTP_STATUS_PREFIX_RE.sub("", text, count=1)
        if not body.startswith("{"):
            break
        try:
            inner = _error_body_message(json.JSONDecoder().raw_decode(body)[0])
        except ValueError:
            break
        if not inner:
            break
        text = inner
    unsupported = _UNSUPPORTED_MODEL_RE.search(text)
    if unsupported:
        return unavailable_model_error(unsupported.group(1), _offered_models())
    return text


def _codex_missing_status() -> str:
    return (
        "Codex CLI not found — Ducky is installing it automatically "
        "(not the ChatGPT desktop app). Send another message in a moment."
    )


def _normalize_codex_extra_args(extra: str) -> list[str]:
    """Map legacy flags (e.g. --full-auto) onto current `codex exec` options.

    Never emit ``--sandbox`` / ``-s`` — Codex 0.153+ rejects that next to
    ``--approve-for-me`` (Test, first chat turn, and any saved default args).
    """
    raw = (extra or "").strip()
    parts = shlex.split(raw, posix=False) if raw else []
    out: list[str] = []
    i = 0
    saw_sandbox = False
    while i < len(parts):
        tok = parts[i]
        if tok == "--approve-for-me":
            i += 1
            continue
        if tok in ("--full-auto", "-a", "--ask-for-approval"):
            if not saw_sandbox:
                out.extend(["-c", 'sandbox_mode="workspace-write"'])
                saw_sandbox = True
            i += 1
            if tok in ("-a", "--ask-for-approval") and i < len(parts) and not parts[i].startswith("-"):
                i += 1
            continue
        if tok in ("-s", "--sandbox"):
            if i + 1 < len(parts) and not parts[i + 1].startswith("-"):
                out.extend(["-c", f'sandbox_mode="{parts[i + 1]}"'])
                saw_sandbox = True
                i += 2
            else:
                i += 1
            continue
        out.append(tok)
        i += 1
    if not saw_sandbox:
        out.extend(["-c", 'sandbox_mode="workspace-write"'])
    return out


_CODEX_PROFILE = "ducky-uefn"
_TOML_BEGIN = "# BEGIN UEFN-DUCKY"
_TOML_END = "# END UEFN-DUCKY"
# `codex exec` hard-sets session approval to Never. MCP tools then die with
# "approval policy is never" unless the server is pre-approved (`approve`,
# not `auto`). `-c` on every turn because resume cannot take --approve-for-me.
_APPROVAL_TOML = "approval_policy = \"on-failure\""
_APPROVAL_FLAG = ["-c", 'approval_policy="on-failure"']
_MCP_APPROVE_TOML = 'default_tools_approval_mode = "approve"'
_MCP_APPROVE_FLAG = ["-c", 'mcp_servers.uefn.default_tools_approval_mode="approve"']
# openai/codex#24135: exec ignores default_tools_approval_mode and rejects MCP
# with "approval policy is never". This flag is on `exec` and `exec resume`.
_BYPASS_APPROVALS = ["--dangerously-bypass-approvals-and-sandbox"]
# Codex builds the turn's tool list after waiting only 1 s for optional MCP servers
# (mcp_optional_startup_grace_ms), and Ducky's bridge takes seconds to start, so
# every launch came up with no Ducky tools. Required = wait (startup_timeout_sec)
# and fail the turn loudly if Ducky can't start. Only on Ducky's own launches: the
# shared config.toml also serves the user's own Codex sessions.
_MCP_REQUIRED_FLAG = ["-c", "mcp_servers.uefn.required=true"]
# Codex code mode (0.160+) doesn't list MCP tools at the top level: they live in the
# exec tool, so agents looked at their tool list, saw no Ducky tools and stopped.
_DUCKY_TOOLS_HINT = (
    "Ducky's tools (MCP server 'uefn') may not be in your top-level tool list. If they "
    "aren't, they are inside your exec tool: call them as "
    "`await tools.mcp__uefn__<tool_name>({...})` (e.g. tools.mcp__uefn__ducky_get_plan) "
    "and list them with Object.keys(tools). Never conclude Ducky tools are missing "
    "without checking there. A name that is not there either runs as "
    "`await tools.mcp__uefn__ducky_call_tool({name: \"<tool_name>\", arguments: {...}})`; for "
    "UEFN's own tools start with the name unreal__list_toolsets, and if that is an unknown tool, "
    "UEFN is still loading: call ducky_wait_uefn_ready once, then try again. One error ends the "
    "whole script, so run the rest again without it. A failed call or tool lookup is no reason "
    "to end your turn: read the error, try another way and finish what the person asked. "
    "Use Ducky's tools only: your shell, sub-agents and web search "
    "are off. Run commands with ducky_terminal_open then ducky_terminal_run, and edit files "
    "with Ducky's workspace_* edit tools, never apply_patch."
)
_WEB_OFF_HINT = "your shell, sub-agents and web search are off."
_WEB_ON_HINT = (
    "your shell and sub-agents are off. Your own web search is on: look things up with it "
    "(pictures: Ducky's web_search with images=true)."
)

# Ducky's tools ride on every Ducky turn, so Codex's own are off: commands run in a Ducky
# terminal the person can watch and stop, helpers are Ducky chats, the web is Ducky's
# web_search (Codex' own once the person allowed the web in the chat, own_web_search.py),
# pictures it looks at go through view_image. Codex cannot switch apply_patch off; the rules
# above tell it never to use it. Image generation stays on: it runs nothing and edits
# nothing, and the pictures it makes show in the chat (_keep_codex_pictures).
# Codex reconnects a dead Responses stream by itself (its own idle timeout is minutes),
# so a run that prints no line at all for this long is wedged, not thinking: the longest
# silent reasoning step measured on a 144k-token gpt-6.1-sol thread was 2.5 minutes
# (Oct 13 2026, 30 steps). Ducky stops such a run and resumes the thread once.
CODEX_SILENCE_LIMIT_S = 15 * 60


class _SilenceWatchdog:
    """Stops a Codex run that has printed nothing for ``limit_s``.

    ``cancel`` is what ``run_streaming_process`` watches: it fires on the person's own
    stop (forwarded from ``user_cancel``) or on silence; ``stalled`` tells the two apart.
    """

    def __init__(self, user_cancel: threading.Event | None, limit_s: float) -> None:
        self.user_cancel = user_cancel
        self.limit_s = float(limit_s)
        self.cancel = threading.Event()
        self.stalled = False
        self._last = time.monotonic()
        self._stop = threading.Event()

    def touch(self) -> None:
        self._last = time.monotonic()

    def _run(self) -> None:
        while not self._stop.wait(0.25):
            if self.user_cancel is not None and self.user_cancel.is_set():
                self.cancel.set()
                return
            if time.monotonic() - self._last >= self.limit_s:
                self.stalled = True
                self.cancel.set()
                return

    def __enter__(self) -> _SilenceWatchdog:
        threading.Thread(target=self._run, daemon=True, name="codex-silence").start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()


_STREAM_DROP_MARKERS = (
    "stream disconnected",
    "websocket closed",
    "before response.completed",
    "reconnecting...",
)


def is_stream_drop(*texts: str | None) -> bool:
    """True when a failed turn died on Codex's Responses WebSocket being closed by the
    server (openai/codex issues 30933, 24533, 43517): the thread is fine, the transport
    was not, so the same turn can be run again."""
    blob = " ".join(str(t or "") for t in texts).lower()
    return any(marker in blob for marker in _STREAM_DROP_MARKERS)


# Waits before starting Codex again when Ducky's own tool server refused the handshake.
TOOLS_RETRY_WAITS_S = (2.0, 5.0, 10.0, 20.0)
_TOOLS_DOWN_RE = re.compile(r"required mcp servers failed to initialize:[^|\n]*\buefn:", re.I)
TOOLS_DOWN_ERROR = (
    "Ducky's tools did not answer, so Codex could not start. Ducky tried again for about "
    "half a minute. Nothing in this message ran. Restart UEFN Ducky, then send it again."
)


def is_tools_down(*texts: str | None) -> bool:
    """True when Codex never started a thread because Ducky's MCP server was not ready.

    The server answers every request with an error while the app behind it is restarting,
    and Codex gives up within a second ("discover and legacy initialize both failed").
    """
    return any(_TOOLS_DOWN_RE.search(str(t or "")) for t in texts)


WEB_SEARCH_OFF = 'web_search="disabled"'
WEB_SEARCH_ON = 'web_search="live"'
DUCKY_ONLY_FLAGS = [
    "-c", "features.shell_tool=false",
    "-c", "features.unified_exec=false",
    "-c", "features.multi_agent=false",
    "-c", "features.browser_use=false",
    "-c", "features.computer_use=false",
    "-c", "features.view_image=false",
    "-c", WEB_SEARCH_OFF,
]


def ducky_only_flags(web_search: bool = False) -> list[str]:
    return [WEB_SEARCH_ON if web_search and flag == WEB_SEARCH_OFF else flag for flag in DUCKY_ONLY_FLAGS]


_PICTURE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def _keep_codex_pictures(home: Path, thread_id: str, conv_id: str, since: float) -> int:
    """Pictures Codex made this turn go to the chat, which shows them under the reply.

    Codex saves each one under CODEX_HOME/generated_images/<thread id>/; its JSON output
    does not report them.
    """
    folder = home / "generated_images" / str(thread_id or "")
    if not thread_id or not conv_id or not folder.is_dir():
        return 0
    try:
        try:
            from backend.plugin_api import note_image_file
        except ImportError:  # app older than backend.plugin_api
            from frontend.ui_web.generated_images import note_image_file
    except ImportError:
        return 0  # a Ducky without inline pictures
    kept = 0
    for path in sorted(folder.iterdir(), key=lambda item: item.stat().st_mtime):
        try:
            if path.suffix.lower() in _PICTURE_SUFFIXES and path.is_file() and path.stat().st_mtime >= since - 1:
                kept += bool(note_image_file(path, conv_id=conv_id, gateway="codex"))
        except OSError:
            continue
    return kept


def ducky_launch_flags(mode: str = "agent") -> list[str]:
    """Approval, MCP and readiness flags for every Ducky-launched Codex turn (exec and resume)."""
    if normalize_coding_mode(mode) != "agent":
        # MCP approval is separate from native shell sandboxing. This does not
        # provide the MCP mutation boundary or imply read-only MCP access.
        # Saved execpolicy allow rules can run commands outside the sandbox.
        # Unsupported CLIs must fail on this option, never retry without it.
        return ["--ignore-rules", "-c", 'approval_policy="never"'] + list(_MCP_APPROVE_FLAG) + list(_MCP_REQUIRED_FLAG)
    return list(_APPROVAL_FLAG) + list(_MCP_APPROVE_FLAG) + list(_MCP_REQUIRED_FLAG) + list(_BYPASS_APPROVALS)


def with_ducky_tools_hint(prompt: str, web_search: bool = False) -> str:
    """Every turn, resumed ones too (they never see the first turn's system text again)."""
    hint = _DUCKY_TOOLS_HINT.replace(_WEB_OFF_HINT, _WEB_ON_HINT) if web_search else _DUCKY_TOOLS_HINT
    return hint + "\n\n" + prompt


def inline_prompt_limit(binary: str) -> int:
    """Longest prompt that goes straight on the command line; a longer one goes on stdin.
    CreateProcess takes 32,767 characters and the rest of Codex's argv stays far below 8K;
    a .cmd/.bat shim runs through cmd.exe, which stops at 8,191."""
    return 2500 if Path(binary or "").suffix.lower() in (".cmd", ".bat") else 16000


# `codex exec resume` is a smaller clap parser than `codex exec`.
_EXEC_ONLY_VALUE = {
    "-p",
    "--profile",
    "--add-dir",
    "-s",
    "--sandbox",
    "-C",
    "--cd",
    "--local-provider",
    "--color",
}
_EXEC_ONLY_BARE = {"--approve-for-me", "--oss"}


def _toml_quote(value: str) -> str:
    return json.dumps(value or "", ensure_ascii=False)


_BARE_TOML_KEY = re.compile(r"[A-Za-z0-9_-]+")


def project_mcp_off_flags(cwd: str) -> list[str]:
    """``-c`` overrides that switch off the MCP servers a project's own .codex/config.toml adds.

    Codex reads that file in trusted projects, from the working folder up. Epic's
    ``ModelContextProtocol.GenerateClientConfig`` writes one with ``unreal-mcp``, which
    would give the agent a line to the editor past Ducky. Each override repeats the
    server's transport so it stays a valid server when Codex skips the file (an untrusted
    project). The home folder and above hold Codex's own config and are left alone.
    """
    flags: list[str] = []
    seen: set[str] = set()
    try:
        here = Path(cwd).resolve()
        home = Path.home().resolve()
    except (OSError, RuntimeError):
        return flags
    for folder in (here, *here.parents):
        if folder == home or folder in home.parents:
            break
        try:
            data = tomllib.loads((folder / ".codex" / "config.toml").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        servers = data.get("mcp_servers")
        for name, server in servers.items() if isinstance(servers, dict) else ():
            if name == "uefn" or name in seen or not isinstance(server, dict) or not _BARE_TOML_KEY.fullmatch(name):
                continue
            if isinstance(server.get("url"), str):
                transport = "url=" + _toml_quote(server["url"])
            elif isinstance(server.get("command"), str):
                transport = "command=" + _toml_quote(server["command"])
            else:
                continue
            seen.add(name)
            flags += ["-c", f"mcp_servers.{name}={{{transport}, enabled=false}}"]
    return flags


_BYPASS_FLAG = "--dangerously-bypass-approvals-and-sandbox"
_APPROVE_FOR_ME = "--approve-for-me"


def _sandbox_cli_to_config(parts: list[str]) -> list[str]:
    """`--sandbox` is exclusive with --approve-for-me and with bypass (0.147+)."""
    out: list[str] = []
    i = 0
    while i < len(parts):
        if parts[i] in ("-s", "--sandbox") and i + 1 < len(parts) and not str(parts[i + 1]).startswith("-"):
            out.extend(["-c", f'sandbox_mode="{parts[i + 1]}"'])
            i += 2
            continue
        out.append(parts[i])
        i += 1
    return out


def _one_approval_mode(parts: list[str]) -> list[str]:
    """Codex 0.147+: pick one exclusive family for every exec/resume.

    ``--approve-for-me`` = auto-review + workspace-write.
    ``--dangerously-bypass-approvals-and-sandbox`` = no approvals, no sandbox.
    ``--sandbox`` / ``-s`` cannot pair with either of those.

    Ducky chats need MCP tools without a human click (codex#24135), so bypass
    wins. Never emit --approve-for-me or --sandbox on the same argv.
    """
    out: list[str] = []
    i = 0
    saw_bypass = False
    while i < len(parts):
        tok = parts[i]
        if tok == _APPROVE_FOR_ME:
            i += 1
            continue
        if tok in ("-s", "--sandbox"):
            i += 2 if i + 1 < len(parts) and not str(parts[i + 1]).startswith("-") else 1
            continue
        if tok == _BYPASS_FLAG:
            if not saw_bypass:
                out.append(tok)
                saw_bypass = True
            i += 1
            continue
        out.append(tok)
        i += 1
    if not saw_bypass:
        out.append(_BYPASS_FLAG)
    return out


def _strip_exec_only(parts: list[str]) -> list[str]:
    """Drop flags `codex exec resume` does not accept."""
    out: list[str] = []
    i = 0
    while i < len(parts):
        tok = parts[i]
        if tok in _EXEC_ONLY_BARE:
            i += 1
            continue
        if tok in _EXEC_ONLY_VALUE or tok.startswith("-p=") or tok.startswith("--profile="):
            i += 2 if tok in _EXEC_ONLY_VALUE and i + 1 < len(parts) and not str(parts[i + 1]).startswith("-") else 1
            continue
        out.append(tok)
        i += 1
    return out


def codex_extra_dirs(cwd: str) -> list[Path]:
    """Added projects besides cwd. Codex sandbox writes are limited to these roots."""
    try:
        try:
            from backend.plugin_api import load_recent_projects
        except ImportError:  # app older than backend.plugin_api
            from frontend.ui_web.recent_projects import load_recent_projects
    except Exception:
        return []
    cwd_key = os.path.normcase(str(Path(cwd).resolve()))
    out: list[Path] = []
    for item in load_recent_projects():
        path = Path(item)
        if not path.is_dir():
            continue
        if os.path.normcase(str(path.resolve())) == cwd_key:
            continue
        out.append(path)
    return out


def _writable_roots_flag(dirs: list[Path]) -> list[str]:
    if not dirs:
        return []
    roots = ", ".join(_toml_quote(str(p)) for p in dirs)
    return ["-c", f"sandbox_workspace_write.writable_roots=[{roots}]"]


# Codex rejects a second [mcp_servers.uefn] (duplicate key). Older Ducky / desktop
# writes leave an unmarked copy; the marked block is the one we own.
_UEFN_TOML_TABLES = ("mcp_servers.uefn", "mcp_servers.uefn.env")


def _strip_toml_tables(text: str, names: tuple[str, ...]) -> str:
    want = {n.lower() for n in names}
    out: list[str] = []
    skipping = False
    for line in text.splitlines(keepends=True):
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            skipping = s[1:-1].strip().lower() in want
        if skipping:
            continue
        out.append(line)
    return "".join(out)


def _split_marked_toml(text: str) -> tuple[str, str | None]:
    start = text.find(_TOML_BEGIN)
    end = text.find(_TOML_END)
    if start >= 0 and end > start:
        block = text[start : end + len(_TOML_END)]
        outside = text[:start] + text[end + len(_TOML_END) :]
        return outside, block
    if start >= 0:
        return text[:start], None
    return text, None


def _join_marked_toml(outside: str, block: str) -> str:
    if outside.strip():
        return outside.rstrip() + "\n\n" + block.lstrip("\n")
    return block if block.endswith("\n") else block + "\n"


def _dedupe_unmarked_uefn(text: str) -> str:
    """Drop unmarked [mcp_servers.uefn] copies when the Ducky block already has one."""
    outside, block = _split_marked_toml(text)
    if not block or "[mcp_servers.uefn]" not in block:
        return text
    cleaned = _strip_toml_tables(outside, _UEFN_TOML_TABLES)
    return _join_marked_toml(cleaned, block)


def _codex_home() -> Path:
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")


# The person's own URL server named "uefn" (e.g. Epic's UEFN MCP) moves here: Codex merges
# config layers, so Ducky's per-run `mcp_servers.uefn={command=...}` landed on top of their
# `url` and every launch failed "url is not supported for stdio | in mcp_servers.uefn".
FOREIGN_UEFN_NAME = "uefn_editor"


def _rename_foreign_uefn(text: str) -> str:
    """``text`` with an unmarked URL-based [mcp_servers.uefn] (and its sub-tables) renamed to
    FOREIGN_UEFN_NAME; unchanged when it isn't URL-based or isn't there."""
    outside, block = _split_marked_toml(text)
    try:
        row = (tomllib.loads(outside).get("mcp_servers") or {}).get("uefn")
    except (ValueError, AttributeError):
        return text
    if not isinstance(row, dict) or not isinstance(row.get("url"), str) or row.get("command"):
        return text
    out: list[str] = []
    for line in outside.splitlines(keepends=True):
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            name = s[1:-1].strip()
            if name.lower() == "mcp_servers.uefn" or name.lower().startswith("mcp_servers.uefn."):
                line = line.replace(name, f"mcp_servers.{FOREIGN_UEFN_NAME}" + name[len("mcp_servers.uefn"):], 1)
        out.append(line)
    moved = "".join(out)
    return _join_marked_toml(moved, block) if block else moved


def move_foreign_uefn(*, codex_home: Path | None = None) -> bool:
    """Rename the person's URL-based "uefn" server in config.toml so Ducky's stdio "uefn"
    can start. Their server keeps working under FOREIGN_UEFN_NAME. True if changed."""
    cfg = (Path(codex_home) if codex_home else _codex_home()) / "config.toml"
    try:
        text = cfg.read_text(encoding="utf-8") if cfg.is_file() else ""
    except OSError:
        return False
    new = _rename_foreign_uefn(text)
    if new == text:
        return False
    try:
        _atomic_write_text(cfg, new)
    except OSError:
        return False
    return True


def _atomic_write_text(path: Path, text: str) -> None:
    """Readers see the old complete file or the new complete file."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                break
            except PermissionError as exc:
                # Windows readers may briefly hold a non-delete-sharing handle.
                # Keep the old file intact; never fall back to truncating it.
                if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 4:
                    raise
                time.sleep(0.01 * (2 ** attempt))
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _merge_marked_toml(path: Path, body: str) -> None:
    block = f"{_TOML_BEGIN}\n{body.rstrip()}\n{_TOML_END}\n"
    existing = ""
    if path.is_file():
        try:
            existing = path.read_text(encoding="utf-8")
        except OSError:
            existing = ""
    outside, _old = _split_marked_toml(existing)
    if "[mcp_servers.uefn]" in body:
        outside = _strip_toml_tables(outside, _UEFN_TOML_TABLES)
    _atomic_write_text(path, _join_marked_toml(outside, block))


def _heal_ducky_block(block: str) -> str:
    """Ducky's marked block without its old top-level approval_policy and `auto` MCP mode."""
    lines = [ln for ln in block.splitlines(keepends=True) if not ln.strip().startswith("approval_policy")]
    fixed = (
        "".join(lines)
        .replace('default_tools_approval_mode = "auto"', _MCP_APPROVE_TOML)
        .replace("default_tools_approval_mode = 'auto'", _MCP_APPROVE_TOML)
    )
    if "[mcp_servers.uefn]" in fixed and "default_tools_approval_mode" not in fixed:
        fixed = fixed.replace("[mcp_servers.uefn]", f"[mcp_servers.uefn]\n{_MCP_APPROVE_TOML}", 1)
    return fixed


def heal_codex_approval_policy(*, codex_home: Path | None = None) -> bool:
    """Undo older Ducky writes in the shared config.toml on load.

    Older Ducky put a top-level approval_policy in its block (one block held only
    that line) and rewrote the person's own `never`, overriding their Codex app and
    CLI. Ducky's turns pass approval_policy with `-c`, so the shared config needs
    none: drop Ducky's line, keep everything outside the block, never create the file.
    """
    home = Path(codex_home) if codex_home else _codex_home()
    changed = False
    cfg = home / "config.toml"
    try:
        text = cfg.read_text(encoding="utf-8") if cfg.is_file() else ""
    except OSError:
        return False
    new = text
    outside, block = _split_marked_toml(text)
    if block:
        fixed = _heal_ducky_block(block)
        inner = fixed[len(_TOML_BEGIN) : -len(_TOML_END)]
        if not inner.strip():
            new = outside.strip() + "\n" if outside.strip() else ""
        else:
            new = text.replace(block, fixed, 1)
    new = _dedupe_unmarked_uefn(new)
    if new != text:
        try:
            _atomic_write_text(cfg, new)
        except OSError:
            return False
        changed = True
    extra = home / f"{_CODEX_PROFILE}.config.toml"
    if extra.is_file():
        try:
            et = extra.read_text(encoding="utf-8")
        except OSError:
            et = ""
        en = (
            et.replace('approval_policy = "never"', _APPROVAL_TOML)
            .replace("approval_policy = 'never'", _APPROVAL_TOML)
            .replace('default_tools_approval_mode = "auto"', _MCP_APPROVE_TOML)
            .replace("default_tools_approval_mode = 'auto'", _MCP_APPROVE_TOML)
        )
        if en != et:
            try:
                _atomic_write_text(extra, en)
                changed = True
            except OSError:
                pass
    return changed


def write_codex_uefn_profile(
    mcp_config_path: str,
    *,
    codex_home: Path | None = None,
    per_run: bool = False,
) -> str:
    """Snapshot a run-local override, or atomically write the legacy profile.

    Launch uses per_run: no shared identity/config writes, and the original
    CODEX_HOME still owns authentication, skills and resumable thread storage.
    """
    if not mcp_config_path:
        return ""
    src = Path(mcp_config_path)
    if not src.is_file():
        return ""
    try:
        data = json.loads(src.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    servers = data.get("mcpServers") if isinstance(data, dict) else None
    uefn = servers.get("uefn") if isinstance(servers, dict) else None
    if not isinstance(uefn, dict):
        return ""
    command = str(uefn.get("command") or "").strip()
    if not command:
        return ""
    args = [str(a) for a in (uefn.get("args") or [])]
    env = uefn.get("env") if isinstance(uefn.get("env"), dict) else {}
    if per_run:
        # Explicit empty identity values shadow legacy shared-config identities:
        # Codex merges TOML tables recursively across configuration layers.
        identity_keys = ("DUCKY_RUN_ID", "DUCKY_CONV_ID", "DUCKY_PROFILE_ID",
                         "DUCKY_DUCKY_NAME", "DUCKY_MODEL", "DUCKY_GROUP_ID",
                         "DUCKY_LEADER_CONV_ID", "DUCKY_CODING_AGENT")
        run_env = {key: "" for key in identity_keys}
        run_env.update({str(key): str(value) for key, value in env.items()})
        env_toml = ", ".join(f"{_toml_quote(key)}={_toml_quote(value)}" for key, value in run_env.items())
        return ("mcp_servers.uefn={command=" + _toml_quote(command)
                + ", args=[" + ", ".join(_toml_quote(arg) for arg in args) + "]"
                + ", env={" + env_toml + "}, enabled=true, required=true, "
                + "startup_timeout_sec=60.0, tool_timeout_sec=1000000000000.0, "
                + 'default_tools_approval_mode="approve"}')
    home = Path(codex_home) if codex_home else _codex_home()
    try:
        home.mkdir(parents=True, exist_ok=True)
    except OSError:
        return ""
    lines = [
        _APPROVAL_TOML,
        "",
        "[mcp_servers.uefn]",
        f"command = {_toml_quote(command)}",
        f"args = [{', '.join(_toml_quote(a) for a in args)}]",
        "enabled = true",
        "startup_timeout_sec = 60.0",
        # Codex needs a finite duration; Ducky questions themselves never expire.
        "tool_timeout_sec = 1000000000000.0",
        _MCP_APPROVE_TOML,
    ]
    if env:
        lines.append("")
        lines.append("[mcp_servers.uefn.env]")
        for key in sorted(str(k) for k in env):
            lines.append(f"{key} = {_toml_quote(str(env[key]))}")
    body = "\n".join(lines) + "\n"
    # The shared config.toml is the person's: no top-level approval_policy there.
    shared = "\n".join(lines[2:]) + "\n"
    dest = home / f"{_CODEX_PROFILE}.config.toml"
    try:
        _atomic_write_text(dest, "# Generated by UEFN-Ducky.\n" + body)
        _merge_marked_toml(home / "config.toml", shared)
    except OSError:
        return ""
    return _CODEX_PROFILE


# Long Blender/UEFN chats resume one Codex thread for hours; screenshot-heavy
# threads near ~190k tokens got their stream dropped by the server before any
# reply. Codex compacts before the turn once past this — far below its default.
_AUTO_COMPACT_TOKENS = 150_000


def build_codex_argv(
    *,
    binary: str,
    prompt: str,
    model: str,
    extra_args: str,
    session_id: str,
    image_paths: list[str] | None = None,
    extra_flags: list[str] | None = None,
    reasoning_effort: str = "",
    mode: str = "agent",
) -> list[str]:
    """Argv for one `codex exec --json` turn; resumes ``session_id`` when set."""
    mode = normalize_coding_mode(mode)
    if mode != "agent" and session_id.startswith("-"):
        # A positional resume id must not become a nested-parser bypass option.
        raise ValueError("Codex restricted mode requires a positional session id")
    argv = [binary, "exec"]
    if mode != "agent":
        # Put the native option on the parent parser: exec resume has no -s.
        # Unlike a config-only default, this explicitly selects the sandbox
        # on this invocation, including when resuming a previously writable turn.
        argv.extend(["--sandbox", "read-only"])
    if session_id:
        argv.extend(["resume", session_id])
    argv.extend(["--skip-git-repo-check", "--json"])
    for path in image_paths or []:
        # Codex exec natively attaches images to the initial prompt.
        argv.extend(["--image", path])
    if mode == "agent":
        extra = _sandbox_cli_to_config(_normalize_codex_extra_args(extra_args))
        flags = _sandbox_cli_to_config(list(extra_flags or []))
        if session_id:
            extra = _strip_exec_only(extra)
            flags = _strip_exec_only(flags)
        argv.extend(_one_approval_mode(extra + flags))
    else:
        # The saved default --full-auto is superseded by the selected mode.
        # Reject arbitrary flags/config/profiles rather than trying to blacklist
        # every CLI alias, attached value, future option or config precedence.
        try:
            parts = shlex.split(extra_args or "", posix=False)
        except ValueError:
            raise ValueError("Codex restricted mode does not support these extra arguments") from None
        if any(part != "--full-auto" for part in parts):
            raise ValueError("Codex restricted mode does not support these extra arguments")
        required = ducky_launch_flags(mode)
        if extra_flags and list(extra_flags) != required:
            raise ValueError("Codex restricted mode does not support these extra flags")
        argv.extend(required)
    if not _is_codex_auto_model(model):
        argv.extend(["-m", model])
    effort = (reasoning_effort or "").strip().lower()
    if effort.isalpha() and effort != "off":  # the launch asks only for a level the model lists
        argv.extend(["-c", f"model_reasoning_effort={effort}"])
    # codex exec --json leaves reasoning items empty unless a summary is asked for.
    if not any("model_reasoning_summary" in str(a) for a in argv):
        argv.extend(["-c", "model_reasoning_summary=auto"])
    if not any("model_auto_compact_token_limit" in str(a) for a in argv):
        argv.extend(["-c", f"model_auto_compact_token_limit={_AUTO_COMPACT_TOKENS}"])
    argv.append(prompt)
    return argv


def _reasoning_text(item: dict[str, Any]) -> str:
    """A reasoning item's text: ``text`` and/or ``summary`` (strings or summary_text parts)."""
    parts: list[str] = []
    if isinstance(item.get("text"), str):
        parts.append(item["text"])
    summary = item.get("summary")
    for part in summary if isinstance(summary, list) else []:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and isinstance(part.get("text"), str):
            parts.append(part["text"])
    return "\n\n".join(c for c in (p.replace("<!-- -->", "").strip() for p in parts) if c)


def _mcp_result_text(item: dict[str, Any]) -> str:
    """Flatten mcp_tool_call.result into a short UI string."""
    err = item.get("error")
    if isinstance(err, dict) and err.get("message"):
        return str(err.get("message") or "")
    result = item.get("result")
    if not isinstance(result, dict):
        return truncate_tool_result(str(item.get("aggregated_output") or item.get("output") or ""))
    parts: list[str] = []
    content = result.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
    if parts:
        return truncate_tool_result("\n".join(parts))
    structured = result.get("structured_content")
    if structured is not None:
        try:
            return truncate_tool_result(json.dumps(structured, ensure_ascii=False))
        except (TypeError, ValueError):
            return truncate_tool_result(str(structured))
    return truncate_tool_result(str(item.get("aggregated_output") or item.get("output") or ""))


def _tool_args_from_item(itype: str, item: dict[str, Any]) -> dict[str, Any]:
    """Best-effort arguments for the tool card (path/query/command/etc.)."""
    if itype == "mcp_tool_call":
        args = item.get("arguments")
        out: dict[str, Any] = dict(args) if isinstance(args, dict) else {}
        server = str(item.get("server") or "").strip()
        if server:
            out.setdefault("server", server)
        return out
    if itype == "command_execution":
        cmd = str(item.get("command") or "").strip()
        return {"command": cmd} if cmd else {}
    if itype == "web_search":
        out = {key: item[key] for key in ("query", "url", "pattern") if isinstance(item.get(key), str)}
        action = item.get("action")
        if isinstance(action, dict):
            clean = {key: action[key] for key in ("type", "query", "url", "pattern") if isinstance(action.get(key), str)}
            if isinstance(action.get("queries"), list):
                clean["queries"] = [q for q in action["queries"] if isinstance(q, str)]
            if clean:
                out["action"] = clean
        return out
    if itype == "file_change":
        changes = item.get("changes")
        if isinstance(changes, list):
            paths = [
                str(c.get("path") or "")
                for c in changes
                if isinstance(c, dict) and str(c.get("path") or "").strip()
            ]
            if paths:
                return {"paths": paths, "path": paths[0]}
        return {}
    return {}


def _tool_name_from_item(itype: str, item: dict[str, Any]) -> str:
    if itype == "mcp_tool_call":
        tool = str(item.get("tool") or "").strip()
        server = str(item.get("server") or "").strip()
        if tool and server:
            return f"{server}/{tool}"
        return tool or server or itype
    if itype == "command_execution":
        return str(item.get("command") or itype)
    if itype == "web_search":
        return "web_search"
    if itype == "file_change":
        return "file_change"
    return str(item.get("title") or item.get("tool") or item.get("command") or itype)


def _todo_status_text(item: dict[str, Any]) -> str:
    rows = item.get("items")
    if not isinstance(rows, list) or not rows:
        return "Updating plan…"
    done = 0
    total = 0
    current = ""
    for row in rows:
        if not isinstance(row, dict):
            continue
        total += 1
        if row.get("completed"):
            done += 1
        elif not current:
            current = str(row.get("text") or "").strip()
    if total == 0:
        return "Updating plan…"
    if done >= total:
        return f"Plan complete ({done}/{total})"
    if current:
        return f"Plan {done}/{total} · {current}"
    return f"Plan {done}/{total}"


class _CodexStream:
    """Parses codex exec --json events (new `thread.*/item.*` and legacy `msg` shapes)."""

    def __init__(self, conv_id: str, run_id: str, push: Callable[[dict[str, Any]], None]) -> None:
        self.conv_id = conv_id
        self.run_id = run_id
        self.push = push
        self.session_id = ""
        self.text_parts: list[str] = []
        self.error_text = ""
        self.usage: dict[str, Any] = {}
        # Ordered thinking/text/tool_call blocks in the embedded agent's persisted format,
        # so the turn's steps survive a panel reload (not just the reply).
        self.blocks: list[dict[str, Any]] = []
        self._seg_text: list[str] = []
        self._seg_thinking: list[str] = []
        self._thinking_started = 0.0
        # reasoning item id → its text already shown (item.updated streams it in growing snapshots)
        self._reasoning_seen: dict[str, str] = {}
        # item id → {name, arguments, started_at} for tool/tool_done pairing in the panel UI.
        self._items: dict[str, dict[str, Any]] = {}
        self._shown_tool: str | None = None
        self._tool_queue: list[str] = []
        self._sounds_kept: set[str] = set()

    def _keep_sound(self, item: dict[str, Any]) -> None:
        """A sound from Codex's own Sound plugin plays under the reply and goes to Storage."""
        if item.get("server") == "codex_apps":
            from .codex_sounds import keep_codex_sound

            keep_codex_sound(item, self.conv_id, self._sounds_kept)

    def _emit(self, event: dict[str, Any]) -> None:
        event.setdefault("conv_id", self.conv_id)
        if self.run_id:
            event.setdefault("run_id", self.run_id)
        self.push(event)

    def _emit_status(self, text: str) -> None:
        text = (text or "").strip()
        if text:
            self._emit({"type": "status", "text": text})

    def _emit_text(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        if self.text_parts:
            self.text_parts.append("\n\n")
            self._emit({"type": "text_delta", "text": "\n\n"})
        self.text_parts.append(text)
        if self._seg_text:
            self._seg_text.append("\n\n")
        self._seg_text.append(text)
        self._emit({"type": "text_delta", "text": text})

    def _emit_thinking(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        if self._seg_thinking:
            self._seg_thinking.append("\n\n")
            self._emit({"type": "thinking", "text": "\n\n"})
        self._append_thinking(text)

    def _append_thinking(self, text: str) -> None:
        if not self._seg_thinking:
            self._thinking_started = time.monotonic()
        self._seg_thinking.append(text)
        self._emit({"type": "thinking", "text": text})

    def _take_thinking(self) -> None:
        thinking = "".join(self._seg_thinking).strip()
        if thinking:
            ms = int((time.monotonic() - self._thinking_started) * 1000)
            self.blocks.append({"type": "thinking", "text": thinking, "duration_ms": max(ms, 1)})
        self._seg_thinking = []

    def _on_reasoning(self, item: dict[str, Any]) -> None:
        """Show only what is new: item.updated repeats the whole text so far, item.completed again."""
        rid = str(item.get("id") or "")
        text = _reasoning_text(item)
        seen = self._reasoning_seen.get(rid, "")
        if not text or text == seen:
            return
        if seen and text.startswith(seen):
            self._append_thinking(text[len(seen):])
        else:  # new item, or (rare) a rewritten summary: shown again in full
            self._emit_thinking(text)
        self._reasoning_seen[rid] = text

    def _flush_segments(self) -> None:
        """Move buffered reasoning/narration into blocks (a tool call follows)."""
        self._take_thinking()
        text = "".join(self._seg_text).strip()
        if text:
            self.blocks.append({"type": "text", "text": text})
        self._seg_text = []

    def trailing_text(self) -> str:
        """Narration after the last tool call — the turn's final answer text."""
        return "".join(self._seg_text).strip()

    def finalize_blocks(self) -> list[dict[str, Any]]:
        """Persist trailing thinking; trailing text stays out as message content."""
        self._take_thinking()
        return self.blocks

    def on_line(self, line: str) -> None:
        if not line.startswith("{"):
            return
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            return
        if not isinstance(data, dict):
            return
        kind = str(data.get("type") or "")
        if kind == "thread.started":
            self.session_id = str(data.get("thread_id") or "") or self.session_id
            return
        if kind == "turn.started":
            self._emit_status("Codex is working…")
            return
        if kind in ("item.started", "item.completed", "item.updated"):
            self._on_item(kind, data.get("item") or {})
            return
        if kind == "turn.completed":
            self._on_usage(data.get("usage") or {})
            return
        if kind == "turn.failed":
            err = data.get("error")
            message = err.get("message") if isinstance(err, dict) else err
            self.error_text = codex_error_text(str(message or "")) or "Codex turn failed"
            return
        if kind == "error":
            msg = str(data.get("message") or "") or "Codex error"
            # Transient reconnect notices are progress, not fatal turn failures.
            if "reconnect" in msg.lower():
                self._emit_status(msg)
            else:
                self.error_text = codex_error_text(msg) or "Codex error"
            return
        # Legacy protocol shape: {"id":..,"msg":{"type":"agent_message","message":"..."}}
        msg = data.get("msg")
        if isinstance(msg, dict):
            mtype = str(msg.get("type") or "")
            if mtype == "agent_message":
                self._emit_text(str(msg.get("message") or ""))
            elif mtype in ("agent_reasoning", "agent_reasoning_delta", "reasoning"):
                self._emit_thinking(str(msg.get("text") or msg.get("message") or ""))
            elif mtype == "session_configured":
                self.session_id = str(msg.get("session_id") or "") or self.session_id
            elif mtype == "token_count":
                self._on_usage(msg.get("info") or msg.get("usage") or {})
            elif mtype == "error":
                self.error_text = codex_error_text(str(msg.get("message") or "")) or "Codex error"

    def _on_usage(self, usage: dict[str, Any]) -> None:
        if not isinstance(usage, dict) or not usage:
            return
        inp = int(usage.get("input_tokens") or 0)
        cached = int(usage.get("cached_input_tokens") or usage.get("cache_read_tokens") or 0)
        out = int(usage.get("output_tokens") or 0)
        self.usage = {
            "input_tokens": max(0, inp - cached),
            "cumulative_thread": self.session_id,
            "output_tokens": out,
            "cache_read_tokens": cached,
            "cache_write_tokens": 0,
            "context_tokens": inp,
            "cost_usd": None,
            "num_turns": 0,
            "model": "",
        }

    def _push_tool_start(self, item_id: str) -> None:
        info = self._items.get(item_id) or {}
        name = str(info.get("name") or "tool")
        args = info.get("arguments") if isinstance(info.get("arguments"), dict) else {}
        self._emit(
            {
                "type": "tool",
                "text": f"⚙ {name}",
                "tool": {"name": name, "arguments": args, "status": "pending"},
            }
        )
        self._shown_tool = item_id

    def _push_tool_done(self, item_id: str, payload: dict[str, Any]) -> None:
        self._items.pop(item_id, None)
        self.blocks.append(payload["block"])
        self._emit(payload["event"])

    def _resolve_tool(self, item_id: str, payload: dict[str, Any]) -> None:
        if item_id == self._shown_tool:
            self._push_tool_done(item_id, payload)
            self._shown_tool = None
            self._show_next_queued()
        elif item_id in self._tool_queue and item_id in self._items:
            self._items[item_id]["held"] = payload

    def _show_next_queued(self) -> None:
        while self._shown_tool is None and self._tool_queue:
            item_id = self._tool_queue.pop(0)
            if item_id not in self._items:
                continue
            self._push_tool_start(item_id)
            held = self._items.get(item_id, {}).get("held")
            if held:
                self._push_tool_done(item_id, held)
                self._shown_tool = None

    def _on_item(self, kind: str, item: dict[str, Any]) -> None:
        if not isinstance(item, dict):
            return
        itype = str(item.get("type") or item.get("item_type") or "")
        if itype == "agent_message":
            if kind == "item.completed":
                self._emit_text(str(item.get("text") or ""))
            return
        if itype == "reasoning":
            self._on_reasoning(item)
            return
        if itype == "todo_list":
            self._emit_status(_todo_status_text(item))
            return
        if itype == "error" and kind == "item.completed":
            note = str(item.get("message") or "").strip()
            if note:
                self._emit_status(note)
            return
        if itype in ("command_execution", "mcp_tool_call", "file_change", "web_search"):
            name = _tool_name_from_item(itype, item)
            args = _tool_args_from_item(itype, item)
            item_id = str(item.get("id") or "") or f"{itype}-{len(self._items) + len(self.blocks)}"
            if kind == "item.started":
                self._flush_segments()
                self._items[item_id] = {
                    "name": name,
                    "arguments": args,
                    "started_at": time.monotonic(),
                    "started_wall": time.time(),
                }
                if self._shown_tool is None:
                    self._push_tool_start(item_id)
                else:
                    self._tool_queue.append(item_id)
            elif kind == "item.completed":
                info = self._items.get(item_id)
                # A completed item we never saw start still needs an intent row
                # so the UI's positional tool/tool_done pairing lines up.
                if info is None:
                    self._flush_segments()
                    info = {"name": name, "arguments": args, "started_at": 0.0, "started_wall": 0.0}
                    self._items[item_id] = info
                    if self._shown_tool is None:
                        self._push_tool_start(item_id)
                    else:
                        self._tool_queue.append(item_id)
                started = float(info.get("started_at") or 0.0)
                ms = max(1, int(round((time.monotonic() - started) * 1000))) if started > 0 else 0
                failed = str(item.get("status") or "").lower() in ("failed", "error")
                exit_code = item.get("exit_code") if itype == "command_execution" else None
                if isinstance(exit_code, int) and not isinstance(exit_code, bool):
                    failed = failed or exit_code != 0
                status = "error" if failed else "success"
                out_args = info.get("arguments") if isinstance(info.get("arguments"), dict) else args
                if itype == "mcp_tool_call":
                    result_text = _mcp_result_text(item)
                    self._keep_sound(item)
                elif itype == "file_change":
                    changes = item.get("changes") if isinstance(item.get("changes"), list) else []
                    bits = []
                    for c in changes:
                        if isinstance(c, dict) and c.get("path"):
                            bits.append(f"{c.get('kind') or 'update'}: {c.get('path')}")
                    result_text = truncate_tool_result("\n".join(bits) if bits else "")
                elif itype == "web_search":
                    # Completion may supply action details absent from item.started.
                    out_args = {**out_args, **args}
                    if isinstance(out_args.get("action"), dict):
                        out_args["action"] = {**info.get("arguments", {}).get("action", {}), **out_args["action"]}
                    if str(item.get("status") or "").lower() in ("cancelled", "canceled"):
                        status, failed = "cancelled", True
                    payload = {key: item[key] for key in ("query", "title", "url", "excerpt") if isinstance(item.get(key), str)}
                    for key in ("results", "sources"):
                        rows = item.get(key)
                        if isinstance(rows, list):
                            clean_rows = [
                                {field: row[field] for field in ("title", "url", "snippet") if isinstance(row.get(field), str)}
                                for row in rows if isinstance(row, dict) and isinstance(row.get("url"), str)
                            ]
                            # Malformed supplied rows do not establish an empty search.
                            if clean_rows or not rows:
                                payload[key] = clean_rows
                    error = item.get("error")
                    if isinstance(error, dict):
                        error = error.get("message")
                    if isinstance(error, str):
                        payload["error"] = error
                    content = item.get("text", item.get("content"))
                    if isinstance(content, list):
                        content = "\n".join(row["text"] for row in content if isinstance(row, dict) and row.get("type") == "text" and isinstance(row.get("text"), str))
                    if isinstance(content, str) and content:
                        # Keep text last so the existing truncated-JSON card fallback
                        # can still recover the preceding source metadata.
                        payload["text"] = content
                    result_text = truncate_tool_result(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
                else:
                    result_text = truncate_tool_result(
                        str(item.get("aggregated_output") or item.get("output") or "")
                    )
                if isinstance(exit_code, int) and not isinstance(exit_code, bool):
                    # The checkpoint writer preserves result text, including on older hosts.
                    result_text = f"Exit code: {exit_code}\n{result_text}"
                out_name = str(info.get("name") or name)
                tool_payload: dict[str, Any] = {
                    "name": out_name,
                    "arguments": out_args,
                    "status": status,
                    "durationMs": ms,
                    "result": result_text,
                    "hint": "",
                }
                if not failed:
                    try:
                        try:
                            from backend.plugin_api import file_edit_meta_for_stream
                        except ImportError:  # app older than backend.plugin_api
                            from frontend.ui_web.verse_editor.agent_sync import file_edit_meta_for_stream

                        file_edit = file_edit_meta_for_stream(out_name, out_args, result_text)
                        if file_edit:
                            tool_payload["fileEdit"] = file_edit
                    except Exception:
                        pass
                block: dict[str, Any] = {
                    "type": "tool_call",
                    "id": item_id,
                    "name": out_name,
                    "arguments": out_args,
                    "started": float(info.get("started_wall") or 0.0),
                    "duration_ms": ms,
                    "result": {"ok": not failed, "data": result_text, "hint": ""},
                    "status": status,
                }
                if "fileEdit" in tool_payload:
                    block["file_edit"] = tool_payload["fileEdit"]
                event = {
                    "type": "tool_done",
                    "text": f"⚙ {out_name} · {status}" + (f" · {ms}ms" if ms else ""),
                    "success": not failed,
                    "tool": tool_payload,
                }
                self._resolve_tool(item_id, {"block": block, "event": event})

    def finish_unresolved_tools(self, *, cancelled: bool) -> None:
        """Close any still-open chips so nothing spins forever after the turn ends."""
        note = "Cancelled before the tool finished." if cancelled else "Turn ended before the tool reported a result."
        leftovers = ([self._shown_tool] if self._shown_tool else []) + list(self._tool_queue)
        self._tool_queue = []
        for item_id in leftovers:
            if item_id is None or item_id not in self._items:
                continue
            if item_id != self._shown_tool:
                self._push_tool_start(item_id)
            info = self._items[item_id]
            held = info.get("held")
            if held:
                self._push_tool_done(item_id, held)
                self._shown_tool = None
                continue
            name = str(info.get("name") or "tool")
            args = info.get("arguments") if isinstance(info.get("arguments"), dict) else {}
            started = float(info.get("started_at") or 0.0)
            ms = max(1, int(round((time.monotonic() - started) * 1000))) if started > 0 else 0
            self._push_tool_done(
                item_id,
                {
                    "block": {
                        "type": "tool_call",
                        "id": item_id,
                        "name": name,
                        "arguments": args,
                        "started": float(info.get("started_wall") or 0.0),
                        "duration_ms": ms,
                        "result": {"ok": False, "data": note, "hint": ""},
                        "status": "error",
                    },
                    "event": {
                        "type": "tool_done",
                        "text": f"⚙ {name} · error" + (f" · {ms}ms" if ms else ""),
                        "success": False,
                        "tool": {
                            "name": name,
                            "arguments": args,
                            "status": "error",
                            "durationMs": ms,
                            "result": note,
                            "hint": "",
                        },
                    },
                },
            )
            self._shown_tool = None
        self._items.clear()


_RESET_IN_RE = re.compile(r"try again in\s+([\d\s,a-z]+)", re.I)
_UNIT_S = {"d": 86400, "h": 3600, "m": 60, "s": 1}


def limit_reset_at(text: str) -> float | None:
    """When a plan limit lifts, from Codex's "try again in 2 hours 5 minutes" (None: unknown)."""
    m = _RESET_IN_RE.search(text or "")
    if not m:
        return None
    secs = sum(int(n) * _UNIT_S[u[0].lower()] for n, u in re.findall(r"(\d+)\s*([dhms])[a-z]*", m.group(1), re.I))
    return time.time() + secs if secs else None


def _did_work(state: _CodexStream) -> bool:
    """The turn already replied or ran a tool: replaying it could do that twice."""
    return bool("".join(state.text_parts).strip()) or any(b.get("type") != "thinking" for b in state.blocks)


def _next_account_env(env: dict[str, str], reset_at: float | None, conv_id: str) -> dict[str, str] | None:
    """The running login hit its plan limit: mark it full; launch env for this chat's next one, or None."""
    try:
        try:
            from backend.plugin_api import accounts
        except ImportError:  # app older than backend.plugin_api
            from backend.agent import accounts

        full = accounts.current_account("codex")
        accounts.report_limit("codex", full, reset_at)
        nxt = accounts.coding_agent_account_env("codex", conv_id)
        if accounts.current_account("codex") == full:
            return None  # auto-switch off, or every login is full
    except Exception:
        return None  # a core without accounts
    return {**{k: v for k, v in env.items() if k != "CODEX_HOME"}, **nxt}


def _finish_codex_turn(proc: Any, state: _CodexStream, *, session_id: str, timeout_s: float) -> CodingAgentLaunchResult:
    """One Codex run's result. Whatever ended the turn, open tool chips are resolved."""
    state.finish_unresolved_tools(cancelled=proc.cancelled)
    blocks = state.finalize_blocks()
    # Text before tool calls lives in blocks; the trailing segment is the
    # final answer (all of it when no tools ran).
    streamed_all = "".join(state.text_parts).strip()
    result = finalize_cli_turn(
        proc=proc,
        reply=state.trailing_text() or ("" if blocks else streamed_all),
        streamed=bool(streamed_all) or bool(blocks),
        blocks=blocks,
        session_id=session_id,
        new_session=state.session_id or session_id,
        usage=state.usage,
        agent_label="Codex",
        timeout_s=timeout_s,
        error_text=state.error_text,
        stale_session_markers=("resume", "not found"),
    )
    # Ducky shows a failed turn's output tail as the reply when it has none. Codex's
    # stdout is its JSON event stream: never a reply, and never the error either.
    result.output_tail = ""
    raw_tail = str(getattr(proc, "raw_tail", "") or "")
    if raw_tail and result.error == raw_tail:
        result.error = f"Codex stopped without a reply (exit code {proc.returncode})."
    # OpenAI refused Codex's credentials (none, expired or revoked): a sign-in, not an error.
    if result.status == "error" and "401 unauthorized" in (result.error or "").lower():
        result.status = "needs_login"
    if (result.error or "").startswith(_UNAVAILABLE_MODEL):
        _refresh_model_picker()
    return result


class CodexAdapter:
    id = "codex"
    label = "Codex"
    capabilities = CodingAgentCapabilities(
        terminal_agent=True,
        chat_api=False,
        a2a=True,
        mcp_inject=True,
        needs_api_key=False,
        needs_cli=True,
        resume=True,
        **({"supported_modes": (("agent", "ask", "plan") if _HOST_MODE_CONTRACT else ("agent",))}
           if "supported_modes" in _CAPABILITY_PARAMETERS else {}),
    )

    def request_stop(self, conv_id: str) -> bool:
        """Stop asks first: CTRL_BREAK (SIGINT off Windows) so Codex ends the turn itself.

        False (no live process, or a core without process groups / get_process) = core
        kills at once; otherwise core still kills after its grace.
        """
        try:
            from backend.plugin_api import proc_exec
        except ImportError:  # app older than backend.plugin_api
            from backend.agent.coding_agents import proc_exec

        get_process = getattr(proc_exec, "get_process", None)
        if get_process is None or not _PROCESS_GROUP:
            return False
        proc = get_process(conv_id)
        sig = getattr(signal, "CTRL_BREAK_EVENT", None) if os.name == "nt" else signal.SIGINT
        if proc is None or sig is None:
            return False
        try:
            proc.send_signal(sig)
        except (OSError, ValueError):
            return False
        return True

    def detect(self, settings: Any) -> CodingAgentInfo:
        cfg = coding_agent_cfg(settings, self.id)
        enabled = bool(cfg.get("enabled", True))
        override = str(cfg.get("cli_path") or "")
        from .cli_update import read_cli_version, resolve_bin, status_text

        path = resolve_bin(override)
        default_args = str(cfg.get("default_args") or "--full-auto")
        logged_in: bool | None = None
        if path:
            from .codex_auth import codex_logged_in

            logged_in = codex_logged_in(override or path)
            ver = read_cli_version(path)
            extra = status_text()
            status = f"Found: {path}"
            if ver:
                status += f" · v{ver}"
            if logged_in is not None:
                status += " · logged in" if logged_in else " · not logged in (chat will prompt)"
            if extra and extra not in status:
                status += f" · {extra}"
            available = enabled
        else:
            status = _codex_missing_status()
            available = False
        info = CodingAgentInfo(
            id=self.id,
            label=self.label,
            enabled=enabled,
            available=available,
            status=status,
            cli_path=path or override,
            default_args=default_args,
            capabilities=self.capabilities,
            models=_codex_model_rows(),
        )
        # An attribute, not a ctor kwarg, as in Claude Code's detect: older app builds load it too.
        info.logged_in = logged_in  # type: ignore[attr-defined]
        return info

    def launch(
        self,
        *,
        prompt: str,
        system_prompt: str,
        cwd: str,
        conv_id: str,
        model: str,
        mcp_config_path: str,
        extra_args: str,
        cli_path: str,
        env: dict[str, str],
        push: Any,
        session_id: str = "",
        run_id: str = "",
        cancel: threading.Event | None = None,
        timeout_s: float = 0.0,
        image_paths: list[str] | None = None,
        mode: str = "agent",
    ) -> CodingAgentLaunchResult:
        try:
            mode = normalize_coding_mode(mode)
            # Native sandbox flags do not enforce Ducky MCP permissions.
            # Refuse before model/config resolution or any external setup.
            if mode != "agent" and not _HOST_MODE_CONTRACT:
                return _launch_result(
                    ok=False, status="error", upstream_session_id=session_id,
                    requested_mode=mode, effective_mode="",
                    error="Codex Ask/Plan is unavailable because Ducky MCP read-only enforcement is not supported. Use Agent mode or an embedded Ducky model.",
                )
            if mode != "agent":
                # Validate before config files, CLI setup, or progress events.
                build_codex_argv(binary="codex", prompt="", model="auto",
                                 extra_args=extra_args, session_id=session_id, mode=mode)
        except ValueError:
            return _launch_result(
                ok=False, status="error", upstream_session_id=session_id,
                requested_mode=str(mode), effective_mode="",
                error="Codex mode or extra arguments are unsupported for a restricted launch.",
            )
        original_push = push
        env = dict(env or {})
        turn_started = time.time()

        def push(event: dict[str, Any]) -> None:
            original_push({**event, "requested_mode": mode, "effective_mode": ""})

        def with_mode(result: CodingAgentLaunchResult) -> CodingAgentLaunchResult:
            if "requested_mode" in _RESULT_PARAMETERS:
                result.requested_mode = mode
            # The shared finalizer permits a partial reply with nonzero exit.
            # Restricted modes cannot use that reply to confirm a valid launch.
            if mode != "agent" and result.ok and proc.returncode != 0:
                result.ok = False
                result.status = "error"
                result.error = "Codex exited unsuccessfully; restricted mode was not confirmed."
            # A failed/unsupported CLI invocation never confirms enforcement.
            # Success confirms configured native sandbox, not MCP permissions.
            if "effective_mode" in _RESULT_PARAMETERS:
                result.effective_mode = mode if result.ok else ""
            home = Path(env.get("CODEX_HOME") or _codex_home())
            _keep_codex_pictures(home, result.upstream_session_id or session_id, conv_id, turn_started)
            return result

        model_id = normalize_codex_model(model)
        from .cli_update import (
            install_skip_reason,
            resolve_bin,
            should_heal_launch,
            update_cli,
        )

        try:
            move_foreign_uefn()  # their URL "uefn" would merge into ours and stop every launch
        except Exception:
            pass
        try:
            profile_ready = write_codex_uefn_profile(mcp_config_path, per_run=True)
        except Exception:
            # Config errors may contain secrets; keep the launch error fixed.
            # BaseException control flow (including cancellation) must propagate.
            profile_ready = ""
        if not profile_ready:
            return _launch_result(
                ok=False,
                error=(
                    "Ducky tools unavailable: could not write the Codex UEFN MCP profile. "
                    "Check the Ducky MCP configuration and Codex config directory permissions."
                ),
                status="error",
                upstream_session_id=session_id,
                requested_mode=mode,
            )

        binary = resolve_bin(cli_path)
        skip = "" if binary else install_skip_reason()
        if skip:
            return _launch_result(
                ok=False,
                error=(
                    f"Codex CLI not found in this Ducky instance ({skip}). It does not "
                    "install Codex here: the installer changes your user PATH. Install "
                    "Codex from your own Ducky."
                ),
                status="error",
                requested_mode=mode,
            )
        if not binary:
            push(
                {
                    "type": "status",
                    "text": "Codex CLI missing — installing automatically…",
                    "conv_id": conv_id,
                    "run_id": run_id,
                }
            )
            upd = update_cli(cli_path)
            binary = resolve_bin(cli_path) or str(upd.get("cli_path") or "")
            if not binary:
                return _launch_result(
                    ok=False,
                    error=str(upd.get("error") or "Codex CLI not found and auto-install failed"),
                    status="error",
                    requested_mode=mode,
                )
        unavailable = model_unavailable_error(model_id, binary)
        if unavailable:
            # Say so before the turn instead of letting OpenAI refuse it (a 400) mid-chat.
            return _launch_result(
                ok=False,
                error=unavailable,
                status="error",
                upstream_session_id=session_id,
                requested_mode=mode,
            )
        full_prompt = prompt
        # System context only on the first turn; the resumed thread keeps it.
        if system_prompt.strip() and not session_id:
            full_prompt = system_prompt.strip() + "\n\n" + prompt
        if mode != "agent":
            full_prompt = (f"Ducky {mode.title()} mode: inspect read-only; do not change project files. "
                           "Write tools and shell edits are refused. "
                           + ("Create the plan using ducky_create_plan and Ducky plan tools, then stop. "
                              if mode == "plan" else "Answer the question using read-only tools. ")
                           + "\n\n" + full_prompt)
        from . import own_web_search

        web_search = own_web_search.allowed(conv_id, binary, env, extra_args)
        full_prompt = with_ducky_tools_hint(full_prompt, web_search)

        # Windows CreateProcess dies with WinError 206 when argv is huge (a .cmd shim stops
        # at 8,191 characters): a long brief goes to Codex on stdin, prompt "-". It used to
        # be a temp file the agent had to read with its shell first, which Ask/Plan's
        # read-only sandbox blocks, so the agent never saw its instructions.
        stdin_prompt: str | None = None
        launch_prompt = full_prompt
        if len(full_prompt) > inline_prompt_limit(binary):
            stdin_prompt = full_prompt
            launch_prompt = "-"
        extra_flags: list[str] = ducky_launch_flags(mode)
        extra_dirs: list[Path] = []
        skills = Path.home() / ".claude" / "skills"
        if skills.is_dir():
            extra_dirs.append(skills)
        extra_dirs.extend(codex_extra_dirs(cwd))
        if mode == "agent":
            extra_flags.extend(_writable_roots_flag(extra_dirs))
        try:
            from backend.plugin_api import normalize_thinking_effort
        except ImportError:  # app older than backend.plugin_api
            from backend.agent.thinking_effort import normalize_thinking_effort

        effort = supported_effort(model_id, normalize_thinking_effort(str((env or {}).get("DUCKY_THINKING_EFFORT") or "")))
        argv = build_codex_argv(
            binary=binary,
            prompt=launch_prompt,
            model=model_id,
            extra_args=extra_args,
            session_id=session_id,
            image_paths=list(image_paths or []),
            extra_flags=extra_flags,
            reasoning_effort=effort,
            mode=mode,
        )
        # Last command-specific override wins over saved Agent extras. This
        # immutable value is reused on setup repair and works with resume.
        project_off = project_mcp_off_flags(cwd)
        argv[-1:-1] = ["-c", profile_ready, *ducky_only_flags(web_search), *project_off]
        def run_codex(argv: list[str], state: _CodexStream) -> tuple[Any, bool]:
            """One Codex process; True when the silence watchdog, not the person, stopped it."""
            with _SilenceWatchdog(cancel, CODEX_SILENCE_LIMIT_S) as watchdog:

                def on_line(line: str) -> None:
                    watchdog.touch()
                    state.on_line(line)

                proc = run_streaming_process(
                    argv=argv,
                    cwd=cwd,
                    env_extra=env,
                    conv_id=conv_id,
                    on_line=on_line,
                    timeout_s=timeout_s,
                    cancel=watchdog.cancel,
                    stdin_data=stdin_prompt,
                    **_PROCESS_GROUP,
                )
            return proc, watchdog.stalled

        state = _CodexStream(conv_id, run_id, push)
        if session_id:
            push({"type": "status", "text": "Resumed Codex session…", "conv_id": conv_id, "run_id": run_id})
        else:
            push({"type": "status", "text": "Starting Codex…", "conv_id": conv_id, "run_id": run_id})
        proc, stalled = run_codex(argv, state)
        result = _finish_codex_turn(proc, state, session_id=session_id, timeout_s=timeout_s)

        def retry_stopped() -> bool:
            # Terminal output can also contain repair markers. Never replay
            # uncertain work, or begin repair after observing cancellation.
            if cancel is not None and cancel.is_set():
                return True
            if stalled:
                return False  # the silence watchdog stopped this run, not the person
            return proc.cancelled or proc.timed_out or result.status in ("cancelled", "timeout")

        silent_minutes = int(CODEX_SILENCE_LIMIT_S // 60)
        if retry_stopped():
            return with_mode(result)

        def tools_down() -> bool:
            return (not result.ok) and not _did_work(state) and is_tools_down(
                result.error, state.error_text, proc.stderr_tail, proc.raw_tail
            )

        if tools_down():
            for wait_s in TOOLS_RETRY_WAITS_S:
                push({"type": "status", "text": "Ducky's tools are still starting — trying Codex again…",
                      "conv_id": conv_id, "run_id": run_id})
                if (cancel or threading.Event()).wait(wait_s):
                    result.status = "cancelled"
                    result.error = ""
                    return with_mode(result)
                state = _CodexStream(conv_id, run_id, push)
                proc, stalled = run_codex(argv, state)
                result = _finish_codex_turn(proc, state, session_id=session_id, timeout_s=timeout_s)
                if retry_stopped():
                    return with_mode(result)
                if not tools_down():
                    break
            else:
                result.error = TOOLS_DOWN_ERROR
                return with_mode(result)
        dropped = (not result.ok) and is_stream_drop(
            result.error, state.error_text, proc.stderr_tail, proc.raw_tail
        )
        if stalled or dropped:
            # Codex's Responses WebSocket was closed by OpenAI mid-turn (an open Codex
            # CLI issue; it reconnects, then gives up), or the CLI wedged and printed
            # nothing for a quarter of an hour. The thread is intact either way, so
            # run the same turn once more on it instead of leaving the chat stuck.
            push(
                {
                    "type": "status",
                    "text": (
                        f"Codex printed nothing for {silent_minutes} minutes — restarting the step on the same thread…"
                        if stalled
                        else "Codex's connection to OpenAI dropped mid-turn — retrying once…"
                    ),
                    "conv_id": conv_id,
                    "run_id": run_id,
                }
            )
            resume_id = state.session_id or session_id
            argv = build_codex_argv(
                binary=binary,
                prompt=launch_prompt,
                model=model_id,
                extra_args=extra_args,
                session_id=resume_id,
                image_paths=list(image_paths or []),
                extra_flags=extra_flags,
                reasoning_effort=effort,
                mode=mode,
            )
            argv[-1:-1] = ["-c", profile_ready, *ducky_only_flags(web_search), *project_off]
            state = _CodexStream(conv_id, run_id, push)
            proc, stalled = run_codex(argv, state)
            result = _finish_codex_turn(proc, state, session_id=resume_id, timeout_s=timeout_s)
            if retry_stopped():
                return with_mode(result)
            if stalled:
                result.ok = False
                result.status = "error"
                result.error = (
                    f"Codex printed nothing for {silent_minutes} minutes twice in a row, so Ducky "
                    "stopped the turn. Send the message again to continue on the same thread."
                )
                return with_mode(result)
        from .codex_auth import is_limit_error

        limit_text = "\n".join(str(t or "") for t in (result.error, state.error_text, proc.stderr_tail))
        if not result.ok and is_limit_error(limit_text) and not _did_work(state):
            switched = _next_account_env(env, limit_reset_at(limit_text), conv_id)
            if switched is not None:
                # Same turn, next login. Accounts share CODEX_HOME/sessions, so the thread resumes.
                push({"type": "status", "text": "Codex hit this account's usage limit — continuing on the next account…",
                      "conv_id": conv_id, "run_id": run_id})
                env = switched
                if web_search and not own_web_search.on_subscription(binary, env, extra_args, wait=True):
                    argv = [WEB_SEARCH_OFF if part == WEB_SEARCH_ON else part for part in argv]
                state = _CodexStream(conv_id, run_id, push)
                proc, stalled = run_codex(argv, state)
                result = _finish_codex_turn(proc, state, session_id=session_id, timeout_s=timeout_s)
                return with_mode(result)
        if result.ok or not should_heal_launch(
            result.error or "",
            result.reply_text or "",
            proc.stderr_tail,
            proc.raw_tail,
            state.error_text,
        ):
            return with_mode(result)
        if retry_stopped():
            return with_mode(result)
        skip = install_skip_reason()
        if skip:
            result.error = (
                (result.error or "")
                + f"\n\nCodex looks missing or out of date in this Ducky instance ({skip}). "
                "It does not install or update Codex here: the installer changes your user "
                "PATH. Update Codex from your own Ducky."
            )
            return with_mode(result)
        push(
            {
                "type": "status",
                "text": "Codex CLI is stale or missing — updating automatically…",
                "conv_id": conv_id,
                "run_id": run_id,
            }
        )
        if retry_stopped():
            return with_mode(result)
        upd = update_cli(binary)
        if retry_stopped():
            return with_mode(result)
        if not upd.get("ok"):
            result.error = (
                (result.error or "")
                + "\n\nDucky tried to update Codex automatically and failed: "
                + str(upd.get("error") or "unknown")
            )
            return with_mode(result)
        binary = resolve_bin(cli_path) or str(upd.get("cli_path") or binary)
        argv[0] = binary
        state = _CodexStream(conv_id, run_id, push)
        if retry_stopped():
            return with_mode(result)
        proc = run_streaming_process(
            argv=argv,
            cwd=cwd,
            env_extra=env,
            conv_id=conv_id,
            on_line=state.on_line,
            timeout_s=timeout_s,
            cancel=cancel,
            stdin_data=stdin_prompt,
            **_PROCESS_GROUP,
        )
        return with_mode(_finish_codex_turn(proc, state, session_id=session_id, timeout_s=timeout_s))
