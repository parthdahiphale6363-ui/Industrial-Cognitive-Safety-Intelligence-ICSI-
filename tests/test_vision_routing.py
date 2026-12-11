"""Vision calls go to local Ollama, Groq, or report UNAVAILABLE, depending on configuration."""
from icsi import groq_service as gs


def test_ollama_provider_uses_local_openai_endpoint(monkeypatch):
    monkeypatch.setenv("ICSI_AI_PROVIDER", "ollama")
    monkeypatch.setenv("ICSI_OLLAMA_HOST", "http://localhost:11434/")
    monkeypatch.delenv("ICSI_OLLAMA_MODEL", raising=False)
    t = gs._vision_target()
    assert t["url"] == "http://localhost:11434/api/chat" and t["keep_alive"]
    assert t["model"] == gs.DEFAULT_OLLAMA_VISION_MODEL
    assert "Authorization" not in t["headers"]  # nothing leaves the machine with a key


def test_groq_used_only_with_key_and_vision_model(monkeypatch):
    monkeypatch.setenv("ICSI_AI_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("ICSI_GROQ_VISION_MODEL", "")
    monkeypatch.setattr(gs, "VISION_MODEL", "")
    assert gs._vision_target() is None
    monkeypatch.setenv("ICSI_GROQ_VISION_MODEL", "some-vision-model")
    assert gs._vision_target()["url"] == gs.GROQ_API_URL


def test_unconfigured_vision_reports_unavailable(monkeypatch):
    monkeypatch.setenv("ICSI_AI_PROVIDER", "none")
    monkeypatch.setenv("ICSI_GROQ_VISION_MODEL", "")
    monkeypatch.setattr(gs, "VISION_MODEL", "")
    assert gs.analyze_vision_frame("data:image/jpeg;base64,AAAA")["status"] == "UNAVAILABLE"
    assert gs.sentinel_analyze_vision("AAAA")["status"] == "UNAVAILABLE"
