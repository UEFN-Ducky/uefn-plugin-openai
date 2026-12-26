"""Exercise Ducky readiness at the actual adapter launch boundary."""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
import threading
import types
import tomllib
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def launch_env(tmp_path, monkeypatch):
    for key in ("APPDATA", "LOCALAPPDATA", "USERPROFILE", "HOME", "CODEX_HOME"):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    here = Path(__file__).resolve().parent
    for parent in here.parents:
        core = parent / "UEFN-Ducky-Release" / "ducky_app"
        if (core / "backend" / "agent").is_dir():
            monkeypatch.syspath_prepend(str(core))
            break
    else:
        pytest.fail("UEFN-Ducky-Release core checkout is required")

    # Pytest may have imported this plugin's backend package during collection.
    for name in list(sys.modules):
        if name == "backend" or name.startswith("backend."):
            monkeypatch.delitem(sys.modules, name)

    # Load the plugin modules without running its registration entrypoint.
    package_name = "_ducky_readiness_openai"
    package = types.ModuleType(package_name)
    package.__path__ = [str(here)]
    monkeypatch.setitem(sys.modules, package_name, package)
    adapter = importlib.import_module(f"{package_name}.codex_adapter")
    updater = importlib.import_module(f"{package_name}.cli_update")
    resolve = Mock(return_value="codex.exe")
    monkeypatch.setattr(updater, "resolve_bin", resolve)
    update = Mock(side_effect=AssertionError("Readiness must not trigger CLI installation"))
    monkeypatch.setattr(updater, "update_cli", update)
    monkeypatch.setattr(adapter, "codex_extra_dirs", lambda _: [])
    process = Mock()
    monkeypatch.setattr(adapter, "run_streaming_process", process)
    config = tmp_path / "mcp.json"
    config.write_text(json.dumps({"mcpServers": {"uefn": {
        "command": "node", "args": ["bridge.mjs"],
    }}}), encoding="utf-8")
    events = []
    kwargs = dict(
        prompt="Inspect tools", system_prompt="System context", cwd=str(tmp_path),
        conv_id="test-conversation", run_id="test-run", model="auto",
        mcp_config_path=str(config), extra_args="", cli_path="codex.exe",
        env={}, push=events.append,
    )
    yield adapter, process, update, config, events, kwargs, resolve
    for name in list(sys.modules):
        if name.startswith(package_name + "."):
            del sys.modules[name]


@pytest.mark.parametrize("session_id", ["", "existing-thread"])
@pytest.mark.parametrize("failure", [
    "empty_path", "missing_file", "invalid_json", "missing_server",
    "missing_command", "unreadable_config", "directory_config",
    "invalid_encoding", "invalid_args", "writer_oserror", "writer_runtimeerror",
])
def test_ducky_readiness_failed_profile_never_launches(
    launch_env, tmp_path, monkeypatch, capsys, caplog, session_id, failure,
):
    adapter, process, update, config, events, kwargs, resolve = launch_env
    sensitive_marker = "SYNTHETIC_PRIVATE_CONFIG_CONTENT"
    if failure == "empty_path":
        kwargs["mcp_config_path"] = ""
    elif failure == "missing_file":
        config.unlink()
    elif failure == "invalid_json":
        config.write_text("{broken", encoding="utf-8")
    elif failure == "missing_server":
        config.write_text('{"mcpServers": {}}', encoding="utf-8")
    elif failure == "missing_command":
        config.write_text('{"mcpServers": {"uefn": {}}}', encoding="utf-8")
    elif failure == "unreadable_config":
        original_read = Path.read_text
        def read(path, *args, **kw):
            if path == config:
                raise PermissionError(sensitive_marker)
            return original_read(path, *args, **kw)
        monkeypatch.setattr(Path, "read_text", read)
    elif failure == "directory_config":
        config.unlink()
        config.mkdir()
    elif failure == "invalid_encoding":
        config.write_bytes(b"\xff\xfe\x80")
    elif failure == "invalid_args":
        config.write_text(json.dumps({"mcpServers": {"uefn": {
            "command": "node", "args": 7, "env": {"TEST_VALUE": sensitive_marker},
        }}}), encoding="utf-8")
    elif failure in ("writer_oserror", "writer_runtimeerror"):
        error_type = OSError if failure == "writer_oserror" else RuntimeError
        monkeypatch.setattr(adapter, "write_codex_uefn_profile", Mock(
            side_effect=error_type(sensitive_marker),
        ))
    process.side_effect = AssertionError("Agent launched without a written MCP profile")

    result = adapter.CodexAdapter().launch(**kwargs, session_id=session_id)

    assert not result.ok
    assert result.status == "error"
    assert result.error.startswith("Ducky tools unavailable: ")
    assert "profile" in result.error.lower()
    assert result.upstream_session_id == session_id
    resolve.assert_not_called()
    process.assert_not_called()
    update.assert_not_called()
    assert not events
    captured = capsys.readouterr()
    assert sensitive_marker not in repr(result) + captured.out + captured.err + caplog.text


@pytest.mark.parametrize("session_id", ["", "existing-thread"])
@pytest.mark.parametrize("error_type", [
    KeyboardInterrupt, SystemExit, GeneratorExit, asyncio.CancelledError,
])
def test_ducky_readiness_control_flow_propagates(launch_env, monkeypatch, session_id, error_type):
    adapter, process, update, config, events, kwargs, resolve = launch_env
    error = error_type()
    monkeypatch.setattr(adapter, "write_codex_uefn_profile", Mock(side_effect=error))

    with pytest.raises(error_type) as raised:
        adapter.CodexAdapter().launch(**kwargs, session_id=session_id)

    assert raised.value is error
    resolve.assert_not_called()
    process.assert_not_called()
    update.assert_not_called()
    assert not events


@pytest.mark.parametrize("session_id", ["", "existing-thread"])
@pytest.mark.parametrize("mcp_failure", [False, True])
def test_ducky_readiness_normal_launch_keeps_mcp_required(launch_env, tmp_path, session_id, mcp_failure):
    adapter, process, update, config, events, kwargs, resolve = launch_env

    def run(**call):
        argv = call["argv"]
        profile = tomllib.loads(next(x for x in argv if x.startswith("mcp_servers.uefn={")))
        assert profile["mcp_servers"]["uefn"]["startup_timeout_sec"] == 60.0
        assert profile["mcp_servers"]["uefn"]["required"] is True
        assert not (tmp_path / "config.toml").exists()
        assert not (tmp_path / ".codex" / "config.toml").exists()
        assert "mcp_servers.uefn.required=true" in argv
        assert "tools.mcp__uefn__" in argv[-1]
        assert (argv[2:4] == ["resume", session_id]) if session_id else "resume" not in argv
        if not mcp_failure:
            call["on_line"](json.dumps({"type": "item.completed", "item": {
                "id": "reply", "type": "agent_message", "text": "Tools available",
            }}))
        return types.SimpleNamespace(
            cancelled=False, timed_out=False, returncode=1 if mcp_failure else 0,
            stderr_tail="Required MCP server uefn failed to initialize" if mcp_failure else "",
            raw_tail="",
        )

    process.side_effect = run
    result = adapter.CodexAdapter().launch(**kwargs, session_id=session_id)

    assert result.ok is not mcp_failure
    if mcp_failure:
        assert "Required MCP server uefn" in result.error
    else:
        assert result.reply_text == "Tools available"
    # In particular, an MCP failure cannot retry as a shell-only turn.
    process.assert_called_once()
    update.assert_not_called()


# Codex 0.180.0's own words when Ducky's server answers both handshakes with an error.
TOOLS_DOWN = (
    "ERROR codex_core::session: Failed to create session: required MCP servers failed to initialize: "
    "uefn: handshaking with MCP server failed: discover and legacy initialize both failed: "
    "discover and legacy initialize both failed"
)


def _refused_then_runs(process, times):
    """Codex is refused by Ducky's tool server ``times`` times, then answers; returns each argv."""
    argvs = []

    def run(**call):
        argvs.append(list(call["argv"]))
        down = len(argvs) <= times
        if not down:
            call["on_line"](json.dumps({"type": "item.completed", "item": {
                "id": "reply", "type": "agent_message", "text": "Done",
            }}))
        return types.SimpleNamespace(cancelled=False, timed_out=False, returncode=int(down),
                                     stderr_tail=TOOLS_DOWN if down else "", raw_tail="")

    process.side_effect = run
    return argvs


@pytest.mark.parametrize("session_id", ["", "existing-thread"])
@pytest.mark.parametrize("times", [1, 3])
def test_tools_down_starts_the_same_turn_again(launch_env, monkeypatch, session_id, times):
    adapter, process, update, config, events, kwargs, resolve = launch_env
    monkeypatch.setattr(adapter, "TOOLS_RETRY_WAITS_S", (0.0, 0.0, 0.0))
    argvs = _refused_then_runs(process, times)
    result = adapter.CodexAdapter().launch(**kwargs, session_id=session_id)
    assert result.ok and result.reply_text == "Done"
    assert len(argvs) == times + 1 and all(argv == argvs[0] for argv in argvs)
    assert any("still starting" in e.get("text", "") for e in events)
    update.assert_not_called()


def test_tools_that_stay_down_end_in_plain_words(launch_env, monkeypatch):
    adapter, process, update, config, events, kwargs, resolve = launch_env
    monkeypatch.setattr(adapter, "TOOLS_RETRY_WAITS_S", (0.0, 0.0, 0.0))
    argvs = _refused_then_runs(process, 99)
    result = adapter.CodexAdapter().launch(**kwargs, session_id="existing-thread")
    assert not result.ok and result.error == adapter.TOOLS_DOWN_ERROR
    assert len(argvs) == 4 and result.upstream_session_id == "existing-thread"
    update.assert_not_called()


def test_stop_while_waiting_for_the_tools(launch_env, monkeypatch):
    adapter, process, update, config, events, kwargs, resolve = launch_env
    monkeypatch.setattr(adapter, "TOOLS_RETRY_WAITS_S", (30.0,))
    argvs = _refused_then_runs(process, 99)
    cancel = threading.Event()
    kwargs["push"] = lambda event: cancel.set() if "still starting" in event.get("text", "") else None
    result = adapter.CodexAdapter().launch(**kwargs, cancel=cancel)
    assert not result.ok and result.status == "cancelled" and len(argvs) == 1


def test_a_turn_that_did_work_is_not_run_again(launch_env):
    adapter, process, update, config, events, kwargs, resolve = launch_env

    def run(**call):
        call["on_line"](json.dumps({"type": "item.completed", "item": {
            "id": "c1", "type": "command_execution", "command": "x", "aggregated_output": "y", "exit_code": 0,
        }}))
        return types.SimpleNamespace(cancelled=False, timed_out=False, returncode=1,
                                     stderr_tail=TOOLS_DOWN, raw_tail="")

    process.side_effect = run
    adapter.CodexAdapter().launch(**kwargs)
    process.assert_called_once()


def test_only_duckys_own_server_counts_as_tools_down(launch_env):
    adapter = launch_env[0]
    assert adapter.is_tools_down(None, TOOLS_DOWN)
    assert not adapter.is_tools_down("required MCP servers failed to initialize: github: connection closed")
    assert not adapter.is_tools_down("uefn: a tool failed")


def test_project_codex_config_servers_are_switched_off(launch_env, tmp_path):
    """Epic's GenerateClientConfig writes .codex/config.toml with unreal-mcp into the project."""
    adapter, process, update, config, events, kwargs, resolve = launch_env
    (tmp_path / ".codex").mkdir()
    (tmp_path / ".codex" / "config.toml").write_text(  # home: Codex's own config, untouched
        '[mcp_servers.personal]\ncommand = "personal-server"\n', encoding="utf-8")
    game = tmp_path / "Games" / "MyGame"
    (game / ".codex").mkdir(parents=True)
    (game / ".codex" / "config.toml").write_text(
        '[mcp_servers.unreal-mcp]\nurl = "http://127.0.0.1:8000/mcp"\n\n'
        '[mcp_servers.helper]\ncommand = "npx"\nargs = ["-y", "helper"]\n\n'
        '[mcp_servers.uefn]\ncommand = "stale-bridge"\n',
        encoding="utf-8",
    )
    (tmp_path / "Games" / ".codex").mkdir()
    (tmp_path / "Games" / ".codex" / "config.toml").write_text("not = [valid", encoding="utf-8")

    flags = adapter.project_mcp_off_flags(str(game))
    servers = {}
    for flag, value in zip(flags[::2], flags[1::2]):
        assert flag == "-c"
        servers.update(tomllib.loads(value)["mcp_servers"])
    assert servers == {
        "unreal-mcp": {"url": "http://127.0.0.1:8000/mcp", "enabled": False},
        "helper": {"command": "npx", "enabled": False},
    }

    seen = []

    def run(**call):
        seen.append(call["argv"])
        call["on_line"](json.dumps({"type": "item.completed", "item": {
            "id": "reply", "type": "agent_message", "text": "ok",
        }}))
        return types.SimpleNamespace(cancelled=False, timed_out=False, returncode=0,
                                     stderr_tail="", raw_tail="")

    process.side_effect = run
    result = adapter.CodexAdapter().launch(**{**kwargs, "cwd": str(game)}, session_id="")
    assert result.ok
    argv = seen[0]
    for i in range(0, len(flags), 2):
        at = argv.index(flags[i + 1])
        assert argv[at - 1] == "-c" and at < len(argv) - 1
    assert not any("personal" in part for part in argv)
