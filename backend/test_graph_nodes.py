from __future__ import annotations

import json
from pathlib import Path


def test_plugin_declares_nodes():
    data = json.loads((Path(__file__).resolve().parent.parent / "plugin.json").read_text(encoding="utf-8"))
    ids = {n["id"] for n in data["contributes"]["automations"]["nodes"]}
    assert ids == {"openai.complete", "openai.image", "openai.sound"}
    model = next(f for n in data["contributes"]["automations"]["nodes"] if n["id"] == "openai.complete" for f in n["config_fields"] if f["id"] == "model")
    assert model["type"] == "model"


def _load():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "openai_graph_test", Path(__file__).with_name("graph_nodes.py")
    )
    graph_nodes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(graph_nodes)
    return graph_nodes


def test_image_node_takes_a_reference_picture(tmp_path, monkeypatch):
    data = json.loads((Path(__file__).resolve().parent.parent / "plugin.json").read_text(encoding="utf-8"))
    node = next(n for n in data["contributes"]["automations"]["nodes"] if n["id"] == "openai.image")
    assert node["accepts_image"] is True  # core lists it on Edit Image
    assert any(f["id"] == "image" for f in node["config_fields"])

    graph_nodes = _load()
    png = b"\x89PNG\r\n\x1a\n"
    reply = {"data": [{"b64_json": __import__("base64").b64encode(png).decode()}]}
    calls = []
    monkeypatch.setattr(graph_nodes, "_images_http", lambda body, key: calls.append(("generate", body, None)) or reply)
    monkeypatch.setattr(graph_nodes, "_edits_http", lambda body, image, key: calls.append(("edit", body, image)) or reply)
    monkeypatch.setattr(graph_nodes, "_secret", lambda *_a, **_k: "sk-test")
    monkeypatch.setattr(graph_nodes, "_persist", lambda raw, **kw: {"path": str(tmp_path / "out.png")})
    front = tmp_path / "front.png"
    front.write_bytes(png)

    assert graph_nodes.handle_image({"config": {"prompt": "side view", "image": str(front)}})["ok"] is True
    assert calls[-1] == ("edit", {"model": "gpt-image-2", "prompt": "side view", "n": 1, "size": "1024x1024"}, front)
    assert graph_nodes.handle_image({"config": {"prompt": "side view"}, "payload": {"image": {"path": str(front)}}})["ok"] is True
    assert calls[-1][0] == "edit"
    assert graph_nodes.handle_image({"config": {"prompt": "a duck"}})["ok"] is True
    assert calls[-1] == ("generate", {"model": "gpt-image-2", "prompt": "a duck", "n": 1, "size": "1024x1024"}, None)
    missing = graph_nodes.handle_image({"config": {"prompt": "x", "image": str(tmp_path / "nope.png")}})
    assert missing["ok"] is False and "not found" in missing["error"]
    assert len(calls) == 3


def test_a_retired_picture_model_is_sent_as_gpt_image_2(tmp_path, monkeypatch):
    # Dec 10 2026: OpenAI answered "The model 'gpt-image-1' does not exist", and the app (before
    # 1.2.546) names gpt-image-1 for every picture, so every OpenAI picture failed.
    graph_nodes = _load()
    reply = {"data": [{"b64_json": __import__("base64").b64encode(b"\x89PNG").decode()}]}
    sent = []
    monkeypatch.setattr(graph_nodes, "_images_http", lambda body, key: sent.append(body["model"]) or reply)
    monkeypatch.setattr(graph_nodes, "_secret", lambda *_a, **_k: "sk-test")
    monkeypatch.setattr(graph_nodes, "_persist", lambda raw, **kw: {"path": str(tmp_path / "out.png")})
    for asked in ("gpt-image-1", "dall-e-3", "gpt-image-2.5-flare"):
        assert graph_nodes.handle_image({"config": {"prompt": "a duck", "model": asked}})["ok"] is True
    assert sent == ["gpt-image-2", "gpt-image-2", "gpt-image-2.5-flare"]


def test_edits_http_sends_the_picture_as_multipart(tmp_path, monkeypatch):
    graph_nodes = _load()
    front = tmp_path / "front.png"
    front.write_bytes(b"\x89PNGdata")
    sent = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"data": []}'

    def _open(req, timeout=0):
        sent["url"], sent["data"], sent["ct"] = req.full_url, req.data, req.get_header("Content-type")
        return _Resp()

    monkeypatch.setattr(graph_nodes.urllib.request, "urlopen", _open)
    graph_nodes._edits_http({"model": "gpt-image-1", "prompt": "side view"}, front, "sk")
    assert sent["url"].endswith("/v1/images/edits")
    assert sent["ct"].startswith("multipart/form-data; boundary=")
    assert b'name="image"; filename="front.png"' in sent["data"] and b"\x89PNGdata" in sent["data"]
    assert b'name="prompt"\r\n\r\nside view' in sent["data"]


def test_image_writes_png(tmp_path, monkeypatch):
    graph_nodes = _load()

    png = b"\x89PNG\r\n\x1a\n"
    monkeypatch.setattr(graph_nodes, "_images_http", lambda body, key: {"data": [{"b64_json": __import__("base64").b64encode(png).decode()}]})
    monkeypatch.setattr(graph_nodes, "_secret", lambda *_a, **_k: "sk-test")

    saved = {}

    def _save(raw, **kw):
        dest = tmp_path / "out.png"
        dest.write_bytes(raw)
        saved["raw"] = raw
        return {"ok": True, "path": str(dest), "name": "out.png"}

    monkeypatch.setattr(graph_nodes, "_persist", _save)
    out = graph_nodes.handle_image({"config": {"prompt": "a duck"}, "payload": {}})
    assert out["ok"] is True
    assert Path(out["path"]).is_file()
    assert saved["raw"].startswith(b"\x89PNG")
    assert "brainrot" not in Path(graph_nodes.__file__).read_text(encoding="utf-8")


def _app(monkeypatch, stored, picked="default", fresh=True):
    """The app's backend.plugin_api: keys as saved now (``stored``) next to the copy this
    process made at its first read, which still holds the key from before."""
    import sys
    import types

    api = types.ModuleType("backend.plugin_api")
    api.get_key = lambda name: "sk-copy-from-start"
    api.accounts = types.SimpleNamespace(pick_account=lambda name: picked)
    if fresh:
        api.get_key_fresh = stored.get
    monkeypatch.setitem(sys.modules, "backend.plugin_api", api)


def _sent_key(graph_nodes, monkeypatch):
    sent = []
    png = __import__("base64").b64encode(b"\x89PNG\r\n\x1a\n").decode()
    monkeypatch.setattr(graph_nodes, "_images_http", lambda body, key: sent.append(key) or {"data": [{"b64_json": png}]})
    monkeypatch.setattr(graph_nodes, "_persist", lambda raw, **kw: {"path": "out.png"})
    out = graph_nodes.handle_image({"config": {"prompt": "a duck"}})
    return out, sent


def test_a_key_changed_in_settings_is_the_one_sent(monkeypatch):
    """Dec 10 2026: a customer's new key was saved, yet OpenAI kept answering 401 to the old one."""
    graph_nodes = _load()
    _app(monkeypatch, {"openai": "sk-saved-now"})
    out, sent = _sent_key(graph_nodes, monkeypatch)
    assert out["ok"] is True and sent == ["sk-saved-now"]


def test_the_picked_key_account_goes_first_then_the_plain_key(monkeypatch):
    graph_nodes = _load()
    _app(monkeypatch, {"openai": "sk-default", "openai@ab12": "sk-key-2"}, picked="ab12")
    assert _sent_key(graph_nodes, monkeypatch)[1] == ["sk-key-2"]
    _app(monkeypatch, {"openai": "sk-default"}, picked="ab12")  # Key 2 has no key: Default's
    assert _sent_key(graph_nodes, monkeypatch)[1] == ["sk-default"]
    _app(monkeypatch, {})
    out, sent = _sent_key(graph_nodes, monkeypatch)
    assert out == {"ok": False, "error": "OpenAI key required"} and sent == []


def test_an_app_without_get_key_fresh_still_sends_its_key(monkeypatch):
    graph_nodes = _load()
    _app(monkeypatch, {"openai": "sk-saved-now"}, fresh=False)
    assert _sent_key(graph_nodes, monkeypatch)[1] == ["sk-copy-from-start"]


def test_a_refused_picture_says_what_openai_said(monkeypatch):
    import io
    import urllib.error

    graph_nodes = _load()
    monkeypatch.setattr(graph_nodes, "_secret", lambda *_a, **_k: "sk-proj-SECRET1234")

    def refuse(code, body):
        def call(_body, _key):
            raise urllib.error.HTTPError("https://api.openai.com/v1/images/generations", code, "x", {}, io.BytesIO(body))

        monkeypatch.setattr(graph_nodes, "_images_http", call)
        return graph_nodes.handle_image({"config": {"prompt": "a duck"}})

    said = ("Incorrect API key provided: sk-proj-****1234. You can find your API key at "
            "https://platform.openai.com/account/api-keys.")
    out = refuse(401, json.dumps({"error": {"message": said, "code": "invalid_api_key"}}).encode())
    assert out == {"ok": False, "error": f"OpenAI refused the picture (401): {said}"}
    # The key we sent never reaches an error, even if a refusal repeated it whole.
    out = refuse(401, json.dumps({"error": {"message": "bad key sk-proj-SECRET1234"}}).encode())
    assert out["error"] == "OpenAI refused the picture (401): bad key [key]"
    assert refuse(502, b"<html>Bad gateway</html>")["error"] == "OpenAI refused the picture (HTTP 502)"
