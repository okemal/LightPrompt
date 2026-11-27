"""FastAPI endpoint validation and integration tests using test doubles."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app import create_app
from config import Settings


class _StubModelManager:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.unload_called = False

    def status_snapshot(self, speech_loaded: bool = False) -> dict:
        return {
            "active_engine": "idle",
            "busy": False,
            "last_error": None,
            "speech_loaded": speech_loaded,
            "image_config": {
                "width": self._settings.sd_width,
                "height": self._settings.sd_height,
                "steps": self._settings.sd_steps,
                "cfg_scale": self._settings.sd_cfg_scale,
            },
            "models": {
                "llm": {"name": "qwen.gguf", "ready": True},
                "sdxl": {"name": "sdxl.gguf", "ready": True},
                "vae": {"name": "sdxl_vae.safetensors", "ready": True},
                "whisper": {"name": "base", "ready": True},
            },
        }

    async def chat(self, messages: list[dict[str, str]]) -> dict:
        return {"reply": f"Prompt for: {messages[-1]['content']}", "model": "qwen.gguf"}

    async def generate_image(self, prompt: str, seed=None, avoid_seed=None, speech_service=None) -> dict:
        return {
            "image_url": "/generated/test.png",
            "filename": "test.png",
            "prompt": prompt,
            "seed": seed or 12345,
            "width": self._settings.sd_width,
            "height": self._settings.sd_height,
            "elapsed_seconds": 1.2,
        }

    async def unload_all(self, speech_service=None) -> None:
        self.unload_called = True
        if speech_service is not None:
            await speech_service.unload()

    async def shutdown(self, speech_service=None) -> None:
        return None


class _StubSpeechService:
    loaded = False

    async def unload(self) -> None:
        self.loaded = False

    async def transcribe_bytes(self, audio_bytes: bytes, content_type=None, filename=None) -> dict:
        return {"text": f"decoded {len(audio_bytes)} bytes", "language": "en"}


def _make_client(tmp_path: Path) -> tuple[TestClient, _StubModelManager]:
    static_dir = tmp_path / "static"
    static_dir.mkdir(parents=True)
    (static_dir / "index.html").write_text("<html><body>LightPrompt</body></html>", encoding="utf-8")

    settings = Settings(
        base_dir=tmp_path,
        models_dir=tmp_path / "models",
        generated_dir=tmp_path / "generated",
        static_dir=static_dir,
        llm_model_path=tmp_path / "models" / "qwen.gguf",
        sdxl_model_path=tmp_path / "models" / "sdxl.gguf",
        sdxl_vae_path=tmp_path / "models" / "vae.safetensors",
        llama_server_bin="llama-server",
        sd_cli_bin="sd-cli",
        ffmpeg_bin="ffmpeg",
        llama_host="127.0.0.1",
        llama_port=18081,
        sd_width=1024,
        sd_height=1024,
        sd_steps=8,
        sd_cfg_scale=1.0,
        sd_sampler="euler",
        sd_scheduler="sgm_uniform",
        sd_offload_to_cpu=True,
        whisper_model="base",
        llm_idle_timeout_seconds=300,
    )
    mgr = _StubModelManager(settings)
    stt = _StubSpeechService()
    app = create_app(settings=settings, model_manager=mgr, speech_service=stt)  # type: ignore[arg-type]
    return TestClient(app), mgr


def test_status_and_index(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    with client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "LightPrompt" in r_idx.text

        r_status = client.get("/api/status")
        assert r_status.status_code == 200
        assert r_status.json()["active_engine"] == "idle"


def test_chat_validation_and_success(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    with client:
        bad = client.post("/api/chat", json={"messages": [{"role": "user", "content": "   "}]})
        assert bad.status_code == 400

        ok = client.post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "A lighthouse in fog"}]},
        )
        assert ok.status_code == 200
        assert ok.json()["reply"] == "Prompt for: A lighthouse in fog"


def test_generate_image_validation_and_success(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    with client:
        bad = client.post("/api/images/generate", json={"prompt": "   "})
        assert bad.status_code == 400

        ok = client.post("/api/images/generate", json={"prompt": "Golden sunset lake"})
        assert ok.status_code == 200
        assert ok.json()["image_url"] == "/generated/test.png"


def test_transcribe_and_unload(tmp_path: Path) -> None:
    client, mgr = _make_client(tmp_path)
    with client:
        tr = client.post(
            "/api/transcribe",
            files={"audio": ("clip.webm", b"webm-audio-bytes", "audio/webm")},
        )
        assert tr.status_code == 200
        assert tr.json()["text"] == "decoded 16 bytes"

        ul = client.post("/api/unload")
        assert ul.status_code == 200
        assert mgr.unload_called is True
