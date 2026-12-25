"""codex_sound: one `codex exec` turn on ChatGPT's Sound plugin, its WAV downloaded."""
import importlib.util
import io
import json
import sys
import types
import wave
from pathlib import Path

WAV = b"RIFF\x00\x00\x00\x00WAVEfmt "
LINK = "https://files.oaiusercontent.com/files/1/raw?sig=x"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_codex_sounds_pkg.{name}", Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _module(monkeypatch, tmp_path, stdout="", logged_in=True):
    pkg = types.ModuleType("_codex_sounds_pkg")
    pkg.__path__ = [str(Path(__file__).parent)]
    sys.modules["_codex_sounds_pkg"] = pkg
    _load("codex_images")
    mod = _load("codex_sounds")
    monkeypatch.setitem(sys.modules, "_codex_sounds_pkg.cli_update",
                        types.SimpleNamespace(resolve_bin=lambda _p: "codex.exe", read_cli_version=lambda _b: "0.180.0"))
    monkeypatch.setitem(sys.modules, "_codex_sounds_pkg.codex_auth",
                        types.SimpleNamespace(codex_logged_in=lambda _p: logged_in))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    seen = {"links": []}

    def run(argv, input, **_kw):
        seen["argv"], seen["input"] = argv, input
        return types.SimpleNamespace(stdout=stdout, stderr="Warning: harmless", returncode=0)

    def urlopen(link, timeout):
        seen["links"].append(link)
        return io.BytesIO(WAV)

    monkeypatch.setattr(mod.subprocess, "run", run)
    monkeypatch.setattr(mod.urllib.request, "urlopen", urlopen)
    return mod, seen


def _call(tool="sound.generate_audio", link=LINK, file_id="sediment://file_1", **extra):
    content = [{"type": "text", "text": "Task ID: t"}]
    if link:
        content = [
            {"type": "resource_link", "uri": file_id, "name": "a.wav", "mimeType": "audio/wav",
             "_meta": {"openai/downloadUrl": link}},
            {"type": "resource_link", "uri": "sediment://file_2", "name": "a.dat",
             "mimeType": "application/octet-stream", "_meta": {"openai/downloadUrl": LINK + "dat"}},
        ] + content
    return {"id": "i", "type": "mcp_tool_call", "server": "codex_apps", "tool": tool, "error": None,
            "arguments": {"caption": {"description": "A door knock"}}, "result": {"content": content}, **extra}


def _events(*items):
    return "\n".join(json.dumps({"type": "item.completed", "item": item}) for item in items)


def test_the_wav_is_downloaded_and_its_path_returned(tmp_path, monkeypatch):
    mod, seen = _module(monkeypatch, tmp_path, _events(_call(link=""), _call("sound.get_audio_result")))
    data = json.loads(mod.codex_sound("A door knock, close!", seconds=2, output_dir=str(tmp_path / "out")))
    path = Path(data["downloaded"][0])
    assert path.parent == tmp_path / "out" and path.read_bytes() == WAV
    assert path.name.startswith("a-door-knock-close-") and path.suffix == ".wav"
    assert seen["links"] == [LINK]  # the WAV, never the .dat beside it
    assert "Length: 2 seconds" in seen["input"] and "Speak exactly" not in seen["input"]
    assert "features.shell_tool=false" in seen["argv"] and "features.image_generation=false" in seen["argv"]


def test_two_sounds_with_one_name_are_two_files(tmp_path, monkeypatch):
    mod, _seen = _module(monkeypatch, tmp_path, _events(_call()))
    monkeypatch.setattr(mod.time, "strftime", lambda _f: "20261225-120000")
    paths = [json.loads(mod.codex_sound("rain", name="Rain"))["downloaded"][0] for _ in range(2)]
    assert [Path(p).name for p in paths] == ["rain-20261225-120000.wav", "rain-20261225-120000-2.wav"]
    assert Path(paths[0]).parent == tmp_path / "local" / "UEFN-Ducky" / "codex" / "sounds"


def test_speech_sends_the_exact_words(tmp_path, monkeypatch):
    mod, seen = _module(monkeypatch, tmp_path, _events(_call("sound.extend_audio")))
    assert json.loads(mod.codex_sound("calm narrator", speech="Good luck!"))["ok"]
    assert seen["input"].endswith("Speak exactly these words, adding none: Good luck!")


def test_bad_input_never_starts_codex(tmp_path, monkeypatch):
    mod, seen = _module(monkeypatch, tmp_path)
    assert mod.codex_sound("") == "Error: prompt is empty"
    assert mod.codex_sound("rain", seconds=181) == "Error: seconds must be from 0.5 to 180"
    assert mod.codex_sound("rain", seconds="long") == "Error: seconds must be a number"
    assert "argv" not in seen
    mod, seen = _module(monkeypatch, tmp_path, logged_in=False)
    assert "signed out" in mod.codex_sound("rain") and "argv" not in seen


def test_no_sound_says_why(tmp_path, monkeypatch):
    said = {"id": "m", "type": "agent_message", "text": "That request was blocked."}
    mod, _ = _module(monkeypatch, tmp_path, _events(_call(link=""), said))
    assert mod.codex_sound("x") == "Error: ChatGPT made no sound; it said: That request was blocked."
    mod, _ = _module(monkeypatch, tmp_path, _events({"id": "m", "type": "agent_message", "text": "No Sound tool."}))
    error = mod.codex_sound("x")
    assert "it said: No Sound tool." in error and "paid ChatGPT plan" in error
    mod, _ = _module(monkeypatch, tmp_path, json.dumps({"type": "turn.failed", "error": {"message": "usage limit reached"}}))
    assert mod.codex_sound("x") == "Error: usage limit reached"


def _wav(*samples):
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(48000)
        wav.writeframes(b"".join(s.to_bytes(2, "little", signed=True) for s in samples))
    return out.getvalue()


def test_a_silent_sound_carries_a_warning(tmp_path, monkeypatch):
    # Dec 25 2026: a real spoken line came back as 4 seconds of silence, peak 148.
    mod, _ = _module(monkeypatch, tmp_path, _events(_call()))
    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(_wav(0, 148, -148, 3)))
    assert "silent" in json.loads(mod.codex_sound("narrator", speech="Hi"))["warning"]
    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(_wav(0, 3, -9000, 3)))
    assert "warning" not in json.loads(mod.codex_sound("knock"))


def test_a_voice_preview_is_never_the_sound(tmp_path, monkeypatch):
    # A spoken line starts with get_voice, whose answer carries the voice's preview clip.
    preview = _call("sound.get_voice", LINK + "preview")
    mod, seen = _module(monkeypatch, tmp_path, _events(preview, _call("sound.extend_audio", link="")))
    assert mod.codex_sound("narrator", speech="Hi").startswith("Error: ChatGPT made no sound") and seen["links"] == []
    assert mod.keep_codex_sound(preview, "chat-1", set()) == 0


def test_only_openai_wav_links_are_saved(tmp_path, monkeypatch):
    for link in ("https://evil.example/a.wav", "http://files.oaiusercontent.com/a", "https://oaiusercontent.com.evil.example/a"):
        mod, seen = _module(monkeypatch, tmp_path, _events(_call(link=link)))
        assert "not an OpenAI file link" in mod.codex_sound("x") and seen["links"] == []
    mod, _ = _module(monkeypatch, tmp_path, _events(_call()))
    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(b"<html>expired</html>"))
    assert "not a WAV file" in mod.codex_sound("x")


def test_the_workflow_node_saves_in_the_runs_folder(tmp_path, monkeypatch):
    mod, seen = _module(monkeypatch, tmp_path, _events(_call()))
    node = _load("graph_nodes").handle_sound
    out = node({"config": {"prompt": "rain", "seconds": "3"}, "artifact_dir": str(tmp_path / "run")})
    assert out["ok"] and Path(out["path"]).parent == tmp_path / "run" and "Length: 3 seconds" in seen["input"]
    assert node({"config": {}}) == {"ok": False, "error": "prompt is empty"}


def test_a_codex_chats_own_sound_is_kept_once(tmp_path, monkeypatch):
    mod, _ = _module(monkeypatch, tmp_path)
    kept = []
    monkeypatch.setattr(mod, "_show_and_store", lambda path, conv, prompt, _t: kept.append((path.suffix, conv, prompt)))
    seen = set()
    assert mod.keep_codex_sound(_call(link=""), "chat-1", seen) == 0  # still pending
    assert mod.keep_codex_sound(_call(), "chat-1", seen) == 1
    assert mod.keep_codex_sound(_call("sound.get_audio_result", LINK + "2"), "chat-1", seen) == 0  # same file, new link
    assert mod.keep_codex_sound({**_call(file_id="other"), "server": "uefn"}, "chat-1", seen) == 0
    assert kept == [(".wav", "chat-1", "A door knock")]
