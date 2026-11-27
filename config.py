"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _resolve_path(raw: str | None, default: Path) -> Path:
    if not raw:
        return default
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else (BASE_DIR / candidate).resolve()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Centralized configuration for LightPrompt."""

    base_dir: Path
    models_dir: Path
    generated_dir: Path
    static_dir: Path

    llm_model_path: Path
    sdxl_model_path: Path
    sdxl_vae_path: Path

    llama_server_bin: str
    sd_cli_bin: str
    ffmpeg_bin: str

    llama_host: str
    llama_port: int

    sd_width: int
    sd_height: int
    sd_steps: int
    sd_cfg_scale: float
    sd_sampler: str
    sd_scheduler: str
    sd_offload_to_cpu: bool

    whisper_model: str
    llm_idle_timeout_seconds: int


def get_settings() -> Settings:
    """Build settings from environment variables and defaults."""
    models_dir = _resolve_path(os.getenv("MODELS_DIR"), BASE_DIR / "models")
    generated_dir = _resolve_path(os.getenv("GENERATED_DIR"), BASE_DIR / "generated")
    static_dir = _resolve_path(os.getenv("STATIC_DIR"), BASE_DIR / "static")

    default_sdxl = models_dir / "sdxl_lightning_8step-q8_0.gguf"
    fallback_sdxl = models_dir / "sdxl_lightning_8step.safetensors"
    sdxl_env = os.getenv("SDXL_MODEL_PATH")
    if sdxl_env:
        sdxl_model_path = _resolve_path(sdxl_env, default_sdxl)
    elif default_sdxl.exists() or not fallback_sdxl.exists():
        sdxl_model_path = default_sdxl
    else:
        sdxl_model_path = fallback_sdxl

    return Settings(
        base_dir=BASE_DIR,
        models_dir=models_dir,
        generated_dir=generated_dir,
        static_dir=static_dir,
        llm_model_path=_resolve_path(
            os.getenv("LLM_MODEL_PATH"),
            models_dir / "qwen2.5-3b-instruct-q4_k_m.gguf",
        ),
        sdxl_model_path=sdxl_model_path,
        sdxl_vae_path=_resolve_path(
            os.getenv("SDXL_VAE_PATH"),
            models_dir / "sdxl_vae.safetensors",
        ),
        llama_server_bin=os.getenv("LLAMA_SERVER_BIN", "llama-server"),
        sd_cli_bin=os.getenv("SD_CLI_BIN", "sd-cli"),
        ffmpeg_bin=os.getenv("FFMPEG_BIN", "ffmpeg"),
        llama_host=os.getenv("LLAMA_HOST", "127.0.0.1"),
        llama_port=int(os.getenv("LLAMA_PORT", "8081")),
        sd_width=int(os.getenv("SD_WIDTH", "1024")),
        sd_height=int(os.getenv("SD_HEIGHT", "1024")),
        sd_steps=int(os.getenv("SD_STEPS", "8")),
        sd_cfg_scale=float(os.getenv("SD_CFG_SCALE", "1.0")),
        sd_sampler=os.getenv("SD_SAMPLER", "euler"),
        sd_scheduler=os.getenv("SD_SCHEDULER", "sgm_uniform"),
        sd_offload_to_cpu=_env_bool("SD_OFFLOAD_TO_CPU", True),
        whisper_model=os.getenv("WHISPER_MODEL", "base"),
        llm_idle_timeout_seconds=int(os.getenv("LLM_IDLE_TIMEOUT_SECONDS", "300")),
    )
