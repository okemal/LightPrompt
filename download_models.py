"""Download and prepare local LLM, SDXL, and Whisper models for LightPrompt."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv
from faster_whisper import WhisperModel
from huggingface_hub import hf_hub_download

from config import BASE_DIR, get_settings

LLM_REPO = "Qwen/Qwen2.5-3B-Instruct-GGUF"
LLM_FILENAME = "qwen2.5-3b-instruct-q4_k_m.gguf"

SDXL_REPO = "ByteDance/SDXL-Lightning"
SDXL_FP16_FILENAME = "sdxl_lightning_8step.safetensors"
SDXL_GGUF_FILENAME = "sdxl_lightning_8step-q8_0.gguf"

SDXL_VAE_REPO = "madebyollin/sdxl-vae-fp16-fix"
SDXL_VAE_FILENAME = "sdxl_vae.safetensors"


def _download_file(repo_id: str, filename: str, target_dir: Path, token: str | None) -> Path:
    target_path = target_dir / filename
    if target_path.exists() and target_path.stat().st_size > 0:
        print(f"[skip] Already present: {target_path}")
        return target_path

    print(f"[download] {repo_id}/{filename} -> {target_path}")
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(target_dir),
        token=token,
    )
    return Path(downloaded)


def _convert_sdxl_to_q8(sd_cli_bin: str, src_path: Path, dst_path: Path) -> None:
    if dst_path.exists() and dst_path.stat().st_size > 0:
        print(f"[skip] Already quantized: {dst_path}")
        return

    if not shutil.which(sd_cli_bin):
        raise RuntimeError(f"Required binary not found on PATH: {sd_cli_bin}")

    tmp_path = dst_path.with_suffix(".tmp.gguf")
    if tmp_path.exists():
        tmp_path.unlink()

    cmd = [
        sd_cli_bin,
        "-M",
        "convert",
        "-m",
        str(src_path),
        "-o",
        str(tmp_path),
        "--type",
        "q8_0",
    ]
    print(f"[convert] Quantizing SDXL to Q8_0 GGUF: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    if not tmp_path.exists() or tmp_path.stat().st_size == 0:
        raise RuntimeError("sd-cli conversion finished without producing a valid GGUF file.")
    tmp_path.replace(dst_path)
    print(f"[ok] Created quantized SDXL model: {dst_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download LightPrompt local models.")
    parser.add_argument(
        "--keep-fp16",
        action="store_true",
        help="Keep the 6.5 GiB FP16 SDXL safetensors file after Q8_0 quantization.",
    )
    args = parser.parse_args()

    load_dotenv(BASE_DIR / ".env")
    token = os.getenv("HF_TOKEN") or None
    settings = get_settings()
    settings.models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sub-4B LLM (Qwen2.5-3B-Instruct Q4_K_M)
    _download_file(LLM_REPO, LLM_FILENAME, settings.models_dir, token)

    # 2. SDXL FP16-fix VAE
    _download_file(SDXL_VAE_REPO, SDXL_VAE_FILENAME, settings.models_dir, token)

    # 3. SDXL-Lightning 8-step -> quantize to Q8_0 GGUF for 6 GB VRAM / 16 GB RAM
    sdxl_gguf = settings.models_dir / SDXL_GGUF_FILENAME
    sdxl_fp16 = settings.models_dir / SDXL_FP16_FILENAME
    if not (sdxl_gguf.exists() and sdxl_gguf.stat().st_size > 0):
        _download_file(SDXL_REPO, SDXL_FP16_FILENAME, settings.models_dir, token)
        _convert_sdxl_to_q8(settings.sd_cli_bin, sdxl_fp16, sdxl_gguf)
        if not args.keep_fp16 and sdxl_fp16.exists():
            print(f"[cleanup] Removing intermediate FP16 checkpoint: {sdxl_fp16}")
            sdxl_fp16.unlink()
    else:
        print(f"[skip] Already present: {sdxl_gguf}")

    # 4. Pre-cache CPU Whisper STT model
    print(f"[download] Caching faster-whisper model '{settings.whisper_model}' (CPU int8)...")
    model = WhisperModel(settings.whisper_model, device="cpu", compute_type="int8")
    del model
    print("[ok] All models are downloaded and ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
