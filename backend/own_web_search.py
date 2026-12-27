"""When a turn may use Codex' own web search.

It follows the person's answer to Ducky's own question ("Allow web search in this chat?").
Codex can't ask before a search, so its search is on only in a chat that is already allowed
when the turn starts; until then Ducky's `web_search` asks, and the next turn has it.
"""

from __future__ import annotations

import os
import threading
import time
import tomllib
from pathlib import Path
from typing import Mapping

_LOGIN_KEEP_S = 300.0

_lock = threading.Lock()
# (program, login folder) -> (when it was asked, on a plan)
_logins: dict[tuple[str, str], tuple[float, bool]] = {}
_asking: set[tuple[str, str]] = set()


def chat_allows(conv_id: str) -> bool:
    """Ducky's own rule for this chat, read now. Anything unclear is a no."""
    try:
        try:
            from backend.plugin_api import _access_mode, load_conversation_meta, permission_block
        except ImportError:  # app older than backend.plugin_api
            from backend.tools.core.web_lookup import _access_mode, permission_block
            from frontend.ui_web.project_chats import load_conversation_meta

        return permission_block(load_conversation_meta(conv_id), _access_mode()) is None
    except Exception:
        return False


def _other_provider(home: str, extra_args: str) -> bool:
    """The turn runs on something else than the ChatGPT login (a local model, a key's provider)."""
    if "model_provider" in extra_args or "--oss" in extra_args:
        return True
    try:
        folder = Path(home) if home else Path.home() / ".codex"
        config = tomllib.loads((folder / "config.toml").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return True
    return str(config.get("model_provider") or "openai") != "openai"


def _look(key: tuple[str, str]) -> bool:
    """Ask Codex which login it has and keep the answer."""
    from .codex_auth import codex_plan_login

    asked = time.monotonic()
    plan = codex_plan_login(*key)
    with _lock:
        kept = _logins.get(key)
        if kept is None or kept[0] <= asked:  # else a later look is already in
            if plan is None:
                _logins.pop(key, None)  # it could not say: a no until it can
            else:
                _logins[key] = (asked, plan)
    return bool(plan)


def _look_later(key: tuple[str, str]) -> None:
    with _lock:
        if key in _asking:
            return
        _asking.add(key)

    def run() -> None:
        try:
            _look(key)
        except Exception:
            with _lock:
                _logins.pop(key, None)
        finally:
            with _lock:
                _asking.discard(key)

    threading.Thread(target=run, daemon=True, name="codex-login-look").start()


def on_subscription(
    binary: str, env: Mapping[str, str] | None, extra_args: str = "", *, wait: bool = False
) -> bool:
    """The login this turn runs on is a ChatGPT plan, where a search costs nothing extra.

    A turn never waits for the look: the last answer counts, and an old one is renewed for
    the next turn. With no answer yet it is a no. ``wait``: the turn moves to another login,
    so ask now."""
    env = env or {}
    if str(env.get("CODEX_API_KEY") or os.environ.get("CODEX_API_KEY") or "").strip():
        return False
    home = str(env.get("CODEX_HOME") or os.environ.get("CODEX_HOME") or "")
    if _other_provider(home, extra_args or ""):
        return False
    key = (binary, home)
    with _lock:
        kept = _logins.get(key)
    if wait:
        return _look(key)
    if not kept or time.monotonic() - kept[0] >= _LOGIN_KEEP_S:
        _look_later(key)
    return bool(kept and kept[1])


def allowed(conv_id: str, binary: str, env: Mapping[str, str] | None, extra_args: str = "") -> bool:
    return chat_allows(conv_id) and on_subscription(binary, env, extra_args)

