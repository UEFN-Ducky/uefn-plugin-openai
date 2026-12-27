"""Codex' own web search: only in an allowed chat, only on a ChatGPT login; no live CLI."""
from __future__ import annotations

import json
import sys
import threading
import time
import types
from importlib import import_module
from pathlib import Path

import pytest

if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))
from test_codex_modes import launch_env  # noqa: E402,F401  (fixture)

OFF, ON = 'web_search="disabled"', 'web_search="live"'


@pytest.fixture
def own(launch_env, monkeypatch):  # noqa: F811
    module = import_module(launch_env[0].__package__ + ".own_web_search")
    module._logins.clear()
    module._asking.clear()
    for name in ("CODEX_API_KEY", "CODEX_HOME"):
        monkeypatch.delenv(name, raising=False)
    return module


def _says(monkeypatch, own, text, returncode=0, go=None):
    auth = import_module(own.__package__ + ".codex_auth")
    asked = []

    def codex(cli_path, *args, home=""):
        asked.append((args, home))
        assert go is None or go.wait(10)
        return types.SimpleNamespace(stdout="", stderr=text, returncode=returncode)

    monkeypatch.setattr(auth, "_codex", codex)
    return asked


@pytest.mark.parametrize("mode, allowed, denied, want", [
    ("off", True, False, False),
    ("ask", False, False, False),
    ("ask", True, False, True),
    ("ask", True, True, False),
    ("on", False, False, True),
])
def test_the_chats_answer_decides(own, monkeypatch, mode, allowed, denied, want):
    from backend.tools.core import web_lookup
    from frontend.ui_web import project_chats

    conv = types.SimpleNamespace(id="c", web_access_allowed=allowed, web_access_denied=denied)
    monkeypatch.setattr(web_lookup, "_access_mode", lambda: mode)
    monkeypatch.setattr(web_lookup, "_allows_everything", lambda conv: False)
    monkeypatch.setattr(project_chats, "load_conversation_meta", lambda *_a, **_k: conv)
    assert own.chat_allows("c") is want


@pytest.mark.parametrize("text, code, want", [
    ("Logged in using ChatGPT", 0, True),
    ("Logged in using an API key - sk-***", 0, False),
    ("Not logged in", 1, False),
    ("error: busy", 1, False),
])
def test_only_a_chatgpt_login(own, monkeypatch, tmp_path, text, code, want):
    asked = _says(monkeypatch, own, text, code)
    assert own.on_subscription("codex", {"CODEX_HOME": str(tmp_path)}, wait=True) is want
    assert asked == [(("login", "status"), str(tmp_path))]


def test_a_key_or_another_provider_never(own, monkeypatch, tmp_path):
    asked = _says(monkeypatch, own, "Logged in using ChatGPT")
    env = {"CODEX_HOME": str(tmp_path)}
    assert own.on_subscription("codex", env, wait=True)  # a plan is known: these still count every time
    asked.clear()
    assert own.on_subscription("codex", {**env, "CODEX_API_KEY": "x"}) is False
    assert own.on_subscription("codex", env, "-c model_provider=local") is False
    assert own.on_subscription("codex", env, "--oss") is False
    (tmp_path / "config.toml").write_text('model_provider = "mine"\n', encoding="utf-8")
    assert own.on_subscription("codex", env) is False
    assert not asked


def _looked(own):
    """The look in the background is over."""
    end = time.monotonic() + 10
    while own._asking:
        assert time.monotonic() < end
        time.sleep(0.005)


def _grow_old(own):
    for key, (asked, plan) in list(own._logins.items()):
        own._logins[key] = (asked - own._LOGIN_KEEP_S - 1, plan)


def test_a_turn_never_waits_for_the_look(own, monkeypatch, tmp_path):
    env, go = {"CODEX_HOME": str(tmp_path)}, threading.Event()  # the look hangs
    asked = _says(monkeypatch, own, "Logged in using ChatGPT", go=go)
    assert not own.on_subscription("codex", env)  # nothing known yet: Ducky's web_search is there
    assert not own.on_subscription("codex", env)
    go.set()
    _looked(own)
    assert len(asked) == 1  # one look, however many turns start
    assert own.on_subscription("codex", env) and own.on_subscription("codex", env)
    assert len(asked) == 1
    _grow_old(own)
    go.clear()
    assert own.on_subscription("codex", env)  # the last answer counts at once
    go.set()
    _looked(own)
    assert len(asked) == 2


@pytest.mark.parametrize("text", ["Logged in using an API key - sk-***", "error: busy"])
def test_a_plan_that_became_a_key_is_seen_by_the_turn_after_the_renewal(own, monkeypatch, tmp_path, text):
    env = {"CODEX_HOME": str(tmp_path)}
    _says(monkeypatch, own, "Logged in using ChatGPT")
    assert own.on_subscription("codex", env, wait=True)
    _grow_old(own)
    _says(monkeypatch, own, text)
    own.on_subscription("codex", env)
    _looked(own)
    assert not own.on_subscription("codex", env)
    _looked(own)


@pytest.mark.parametrize("mode", ["agent", "ask", "plan"])
@pytest.mark.parametrize("session_id", ["", "thread-one"])
@pytest.mark.parametrize("on", [True, False])
def test_the_flags_of_a_turn(launch_env, own, monkeypatch, mode, session_id, on):  # noqa: F811
    adapter, _updater, kwargs, calls, _events = launch_env
    monkeypatch.setattr(own, "allowed", lambda *_: on)
    assert adapter.CodexAdapter().launch(**kwargs, mode=mode, session_id=session_id).ok
    argv = calls[0]["argv"]
    assert (ON in argv, OFF in argv) == (on, not on)
    assert argv[argv.index(ON if on else OFF) - 1] == "-c"
    assert "features.shell_tool=false" in argv and "features.multi_agent=false" in argv
    assert ("Your own web search is on" in argv[-1]) is on
    assert ("web search are off" in argv[-1]) is not on


@pytest.mark.parametrize("next_is_plan", [True, False])
def test_the_next_account_at_a_limit_keeps_it_only_on_a_plan(launch_env, own, monkeypatch, next_is_plan):  # noqa: F811
    adapter, _updater, kwargs, calls, _events = launch_env
    monkeypatch.setattr(own, "allowed", lambda *_: True)
    monkeypatch.setattr(own, "on_subscription", lambda _binary, env, _extra, *, wait:
                        wait and next_is_plan and env["CODEX_HOME"] == "two")
    monkeypatch.setattr(adapter, "_next_account_env", lambda *_: {"CODEX_HOME": "two"})
    first = adapter.run_streaming_process.side_effect

    def run(**call):
        if calls:
            return first(**call)
        calls.append(call)
        call["on_line"](json.dumps({"type": "error", "message": "You've hit your usage limit. Try again in 2 hours."}))
        return types.SimpleNamespace(cancelled=False, timed_out=False, returncode=1, stderr_tail="", raw_tail="")

    monkeypatch.setattr(adapter, "run_streaming_process", run)
    assert adapter.CodexAdapter().launch(**kwargs, mode="agent").ok
    assert ON in calls[0]["argv"] and len(calls) == 2
    assert (ON in calls[1]["argv"], OFF in calls[1]["argv"]) == (next_is_plan, not next_is_plan)
