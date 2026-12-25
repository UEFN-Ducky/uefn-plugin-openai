"""Sounds made by ChatGPT's Sound plugin, on the person's ChatGPT sign-in (no API key).

``codex_sound`` runs one ``codex exec`` turn told to use the Sound plugin (Codex's app server
``codex_apps``, tools ``sound.*``). Codex saves nothing itself: each finished sound comes back
in the JSON events as a link to a 48 kHz stereo WAV that expires soon, so the WAV is
downloaded here. Returning its path is enough for Ducky to play it in the chat and to keep it
in General storage.
"""

from __future__ import annotations

import array
import json
import re
import shutil
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Any

from .codex_images import _FLAGS, _codex_home, _error, _failure, _mcp_off_flags, _no_window, _said

TOOL = "codex_sound"
MIN_SECONDS, MAX_SECONDS = 0.5, 180.0  # the Sound plugin's own limit for one sound
_TIMEOUT_S = 20 * 60.0  # it may keep a long sound pending for up to 16 minutes
_MAX_TEXT = 4000
_SILENT_PEAK = 330  # of 32767 (-40 dB): nothing a player would hear
_MAX_BYTES = 100 * 1024 * 1024
_LINK_HOST = ".oaiusercontent.com"
# The calls that answer with a made sound. get_voice answers with a voice's preview clip.
_MAKERS = ("sound.generate_audio", "sound.extend_audio", "sound.get_audio_result")
_INSTRUCTION = (
    "Make exactly one sound with your Sound plugin, following its skill, then stop. Submit it "
    "once; while it is pending, check it with get_audio_result as the skill says. If it is "
    "blocked or fails, do not try again: say why. Do not convert, export or save files, and do "
    "not save a new voice. Reply with one short line when it is done.\n\n"
)


def sound_links(item: Any) -> list[tuple[str, str]]:
    """``(file id, download link)`` of each WAV one finished Sound plugin call made."""
    if not _is_sound_call(item) or item.get("error"):
        return []
    result = item.get("result")
    content = result.get("content") if isinstance(result, dict) else None
    out = []
    for block in content if isinstance(content, list) else ():
        if not isinstance(block, dict) or not str(block.get("mimeType") or "").startswith("audio/"):
            continue
        meta = block.get("_meta")
        link = str(meta.get("openai/downloadUrl") or "") if isinstance(meta, dict) else ""
        if link:
            out.append((str(block.get("uri") or link), link))
    return out


def _is_sound_call(item: Any) -> bool:
    return (isinstance(item, dict) and item.get("type") == "mcp_tool_call"
            and item.get("server") == "codex_apps" and item.get("tool") in _MAKERS)


def _sound_calls(stdout: str) -> list[dict[str, Any]]:
    calls = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "item.completed" and _is_sound_call(event.get("item")):
            calls.append(event["item"])
    return calls


def _file_stem(name: str) -> str:
    """The name plus the time: Storage replaces a file kept under the same name that day."""
    words = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()[:40].strip("-")
    return f"{words or 'sound'}-{time.strftime('%Y%m%d-%H%M%S')}"


def sounds_dir() -> Path:
    from .codex_images import _out_dir

    return _out_dir("").parent / "sounds"


def download(link: str, folder: Path, name: str) -> Path:
    """Save one WAV link in ``folder``. Raises OSError or ValueError with the reason."""
    parts = urllib.parse.urlsplit(link)
    if parts.scheme != "https" or not str(parts.hostname or "").endswith(_LINK_HOST):
        raise ValueError("the sound's link is not an OpenAI file link")
    with urllib.request.urlopen(link, timeout=120) as resp:
        data = resp.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError("the sound is larger than 100 MB")
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("OpenAI sent something that is not a WAV file")
    folder.mkdir(parents=True, exist_ok=True)
    stem = _file_stem(name)
    n = 1
    while True:
        dest = folder / (f"{stem}.wav" if n == 1 else f"{stem}-{n}.wav")
        try:
            with dest.open("xb") as out:  # sounds made side by side never take one name
                out.write(data)
            return dest
        except FileExistsError:
            n += 1


def is_silent(path: Path) -> bool:
    """A 16-bit WAV with nothing to hear in it. Dec 25 2026: a spoken line came back as 4
    seconds of silence (peak 148) and Codex reported it as done."""
    try:
        with wave.open(str(path)) as wav:
            if wav.getsampwidth() != 2:
                return False
            samples = array.array("h", wav.readframes(wav.getnframes()))
    except (OSError, EOFError, ValueError, wave.Error):
        return False
    return not samples or max(max(samples), -min(samples)) < _SILENT_PEAK


def keep_codex_sound(item: Any, conv_id: str, seen: set[str]) -> int:
    """A sound Codex made by itself in a Ducky chat: shown under that reply and kept in Storage,
    like one from ``codex_sound``. ``seen`` holds the files already kept: every status check
    names the same file again. Never raises: a lost sound must not end the turn."""
    kept = 0
    for file_id, link in sound_links(item) if conv_id else ():
        if file_id in seen:
            continue
        try:
            args = item.get("arguments") if isinstance(item.get("arguments"), dict) else {}
            caption = args.get("caption") if isinstance(args.get("caption"), dict) else {}
            prompt = str(caption.get("description") or "")
            started = time.time()
            path = download(link, sounds_dir(), prompt)
            seen.add(file_id)
            _show_and_store(path, conv_id, prompt, started)
            kept += 1
        except Exception:  # noqa: BLE001
            continue
    return kept


def _show_and_store(path: Path, conv_id: str, prompt: str, started: float) -> None:
    try:
        from backend.plugin_api import generated_images
    except ImportError:  # app older than backend.plugin_api
        from frontend.ui_web import generated_images

    generated_images.note_media_file(path, conv_id=conv_id, gateway=TOOL, prompt=prompt)
    try:
        from backend.uefn_plugins.plugin_host.auto_storage import after_plugin_tool
    except ImportError:
        return  # a Ducky that does not keep what plugins make
    after_plugin_tool("openai", TOOL, {"path": str(path)}, started)


def _request(prompt: str, seconds: float, speech: str) -> str:
    text = f"{_INSTRUCTION}Length: {seconds:g} seconds\nSound: {prompt}"
    if speech:
        text += ("\nUse a voice that is already available to you.\n"
                 f"Speak exactly these words, adding none: {speech}")
    return text


def codex_sound(
    prompt: str,
    seconds: float = 5.0,
    speech: str = "",
    name: str = "",
    wait: bool = True,
    output_dir: str = "",
    confirm_spend: bool = False,
) -> str:
    """Make ONE sound with ChatGPT: a sound effect (sfx), ambience, instrumental music or a
    spoken line, as a stereo WAV that plays in the chat and is kept in General storage. Runs on
    your ChatGPT sign-in (paid plan, no API key; counts against its Codex limits). prompt: what
    is heard (source, timing, distance, mood; for a loop say it must loop). seconds: 0.5 to 180.
    speech: the exact words to speak; prompt then describes the voice. name: a short file name.
    Takes about 30 seconds, long ones minutes. Returns JSON {downloaded:[path]}."""
    _ = wait, confirm_spend  # one call that returns the sound; no money is spent
    text, words = str(prompt or "").strip(), str(speech or "").strip()
    if not text:
        return _error("prompt is empty")
    if len(text) + len(words) > _MAX_TEXT:
        return _error(f"prompt and speech are longer than {_MAX_TEXT} characters")
    try:
        length = round(float(seconds), 1)
    except (TypeError, ValueError):
        return _error("seconds must be a number")
    if not MIN_SECONDS <= length <= MAX_SECONDS:
        return _error(f"seconds must be from {MIN_SECONDS:g} to {MAX_SECONDS:g}")
    from .cli_update import read_cli_version, resolve_bin
    from .codex_auth import codex_logged_in

    binary = resolve_bin("")
    if not binary:
        return _error("Codex CLI not found. Settings > LLMs > OpenAI > Codex: press Detect.")
    if codex_logged_in("") is False:
        return _error("Codex is signed out. Settings > LLMs > OpenAI: press Log in.")
    flags = ["features.image_generation=false" if f == "features.image_generation=true" else f for f in _FLAGS]
    flags += ["-c", "model_reasoning_effort=low"]  # it only passes the request on; saves the plan's limit
    workdir = tempfile.mkdtemp(prefix="ducky-codex-sound-")
    try:
        proc = subprocess.run(
            [binary, "exec", *flags, *_mcp_off_flags(_codex_home()), "-C", workdir, "-"],
            input=_request(text, length, words), capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=_TIMEOUT_S, cwd=workdir, **_no_window(),
        )
    except subprocess.TimeoutExpired:
        return _error(f"ChatGPT made no sound in {int(_TIMEOUT_S // 60)} minutes")
    except OSError as exc:
        return _error(f"Codex could not start: {exc}")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    calls = _sound_calls(proc.stdout)
    links = [link for call in calls for _file, link in sound_links(call)]
    if not links:
        return _error(_why_none(proc, bool(calls), read_cli_version(binary)))
    try:
        path = download(links[-1], Path(output_dir) if str(output_dir or "").strip() else sounds_dir(), name or text)
    except (OSError, ValueError) as exc:
        return _error(f"the sound could not be saved: {exc}")
    answer = {"ok": True, "downloaded": [str(path)], "model": "ChatGPT Sound", "seconds": length, "prompt": text}
    if is_silent(path):
        answer["warning"] = "This sound is silent: ChatGPT sent a file with nothing to hear in it. Tell the person."
    return json.dumps(answer)


def _why_none(proc: Any, asked: bool, version: str) -> str:
    # stderr always holds a harmless warning, so only Codex's own error events count here.
    why = _failure(proc.stdout, "")
    if "401" in why or "unauthorized" in why.lower():
        return "Codex is signed out. Settings > LLMs > OpenAI: press Log in."
    if why:
        return why
    said = _said(proc.stdout)
    said = f"; it said: {said}" if said else ""
    if asked:
        return f"ChatGPT made no sound{said}"
    return (f"Codex {version}".strip() + f" did not use ChatGPT's Sound plugin (exit code {proc.returncode}){said}. "
            "Sound needs a paid ChatGPT plan and the Sound plugin switched on in Codex.")
