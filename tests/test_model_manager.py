"""Unit tests for ModelManager mutual exclusion and process lifecycle."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from config import Settings
from model_manager import EngineError, ModelManager


def _make_settings(tmp_path: Path) -> Settings:
    models_dir = tmp_path / "models"
    generated_dir = tmp_path / "generated"
    static_dir = tmp_path / "static"
    models_dir.mkdir()
    generated_dir.mkdir()
    static_dir.mkdir()

    llm_path = models_dir / "qwen2.5-3b-instruct-q4_k_m.gguf"
    sdxl_path = models_dir / "sdxl_lightning_8step-q8_0.gguf"
    vae_path = models_dir / "sdxl_vae.safetensors"
    llm_path.write_bytes(b"fake-llm")
    sdxl_path.write_bytes(b"fake-sdxl")
    vae_path.write_bytes(b"fake-vae")

    return Settings(
        base_dir=tmp_path,
        models_dir=models_dir,
        generated_dir=generated_dir,
        static_dir=static_dir,
        llm_model_path=llm_path,
        sdxl_model_path=sdxl_path,
        sdxl_vae_path=vae_path,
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
        llm_idle_timeout_seconds=0,
    )


class _FakeProcess:
    def __init__(self, returncode: int | None = None) -> None:
        self.pid = 99999
        self.returncode = returncode
        self.terminated = False

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def kill(self) -> None:
        self.returncode = -9

    async def wait(self) -> int:
        return self.returncode or 0


@pytest.mark.asyncio
async def test_generate_image_unloads_llm_and_stt_before_sd_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _make_settings(tmp_path)
    manager = ModelManager(settings)

    fake_llm = _FakeProcess(returncode=None)
    manager._llm_proc = fake_llm
    manager._active_engine = "llm"

    speech_mock = AsyncMock()
    speech_mock.unload = AsyncMock()

    events: list[str] = []

    async def fake_exec(*cmd: str, **kwargs):
        # Verify llama-server was already terminated before sd-cli launches
        assert fake_llm.terminated is True
        assert manager._llm_proc is None
        events.append("sd_cli_started")

        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_bytes(b"\x89PNG\r\n\x1a\nfake-png")

        proc = _FakeProcess(returncode=0)

        async def communicate():
            return b"", b""

        proc.communicate = communicate  # type: ignore[attr-defined]
        return proc

    monkeypatch.setattr("model_manager.shutil.which", lambda _name: "/usr/bin/fake")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    result = await manager.generate_image(
        "A glowing lantern in a misty forest",
        seed=42,
        speech_service=speech_mock,
    )

    assert events == ["sd_cli_started"]
    speech_mock.unload.assert_awaited_once()
    assert manager.active_engine == "idle"
    assert result["seed"] == 42
    assert result["image_url"].startswith("/generated/")
    assert (settings.generated_dir / result["filename"]).exists()


@pytest.mark.asyncio
async def test_generate_image_resets_state_on_sd_cli_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _make_settings(tmp_path)
    manager = ModelManager(settings)

    async def fake_exec(*_cmd: str, **_kwargs):
        proc = _FakeProcess(returncode=1)

        async def communicate():
            return b"", b"CUDA out of memory"

        proc.communicate = communicate  # type: ignore[attr-defined]
        return proc

    monkeypatch.setattr("model_manager.shutil.which", lambda _name: "/usr/bin/fake")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    with pytest.raises(EngineError) as exc_info:
        await manager.generate_image("A neon city")

    assert "CUDA out of memory" in str(exc_info.value)
    assert manager.active_engine == "idle"
    assert manager.busy is False
