# LightPrompt

**LightPrompt** is a local-first AI image studio and voice-enabled prompt assistant web application built for resource-constrained hardware (**16 GB system RAM / 6 GB VRAM**).

- **Figma Design:** [LightPrompt in Figma](https://www.figma.com/design/bfENexyF7J3fs0qVIbbRjS/LightPrompt?m=auto&t=Q6vcmEr3iKtYvAlg-6)

---

## Architecture & Memory Management

Because 6 GB of VRAM cannot comfortably hold both an LLM and an SDXL diffusion pipeline at the same time, LightPrompt enforces **strictly mutually exclusive GPU execution** via `ModelManager` (`model_manager.py`):

1. **Prompt Assistant (LLM):** Runs `Qwen2.5-3B-Instruct` (`Q4_K_M`, ~1.96 GiB) inside system `llama-server` (`llama.cpp` with CUDA offload). It starts on demand on port `8081` and automatically unloads after inactivity (`LLM_IDLE_TIMEOUT_SECONDS`, default `300s`).
2. **Image Studio (SDXL):** Runs `SDXL-Lightning` 8-step (`Q8_0` GGUF + `sdxl-vae-fp16-fix`) via `sd-cli` (`stable-diffusion.cpp`). Before spawning `sd-cli`, `ModelManager` acquires its async GPU lock, **terminates `llama-server`**, and releases the CPU Whisper model from RAM. Once `sd-cli` finishes writing the PNG to `generated/`, the process exits immediately, returning 100% of VRAM and RAM to the OS.
3. **Voice Input (STT):** Captures browser microphone audio via `MediaRecorder`, converts it to 16 kHz mono WAV with `ffmpeg`, and transcribes locally on **CPU** using `faster-whisper` (`base`, `int8`, 0 MiB VRAM) in `speech_service.py`.

---

## Selected Models

| Component | Model | Format / Quantization | Execution |
| :--- | :--- | :--- | :--- |
| Prompt Assistant LLM | `Qwen/Qwen2.5-3B-Instruct-GGUF` | `q4_k_m.gguf` (~2.0 GiB) | `llama-server` (CUDA) |
| Image Generator | `ByteDance/SDXL-Lightning` (8-step) | `sdxl_lightning_8step-q8_0.gguf` | `sd-cli` (CUDA + `--vae-tiling`) |
| SDXL VAE | `madebyollin/sdxl-vae-fp16-fix` | `sdxl_vae.safetensors` | `sd-cli --vae` |
| Speech-to-Text | `Systran/faster-whisper-base` | `int8` | `faster-whisper` (CPU) |

---

## Prerequisites & Quickstart

Ensure `llama-server`, `sd-cli`, `ffmpeg`, and `uv` are installed on `PATH`.

```bash
# 1. Configure Hugging Face token (already present if .env exists)
cp .env.example .env

# 2. Install Python dependencies
uv sync --python 3.13

# 3. Download and quantize local models into models/
uv run python download_models.py

# 4. Start the LightPrompt web server
./run.sh
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

---

## Codebase Map

- [`config.py`](config.py): Loads `.env` and exposes typed `Settings` for model paths, ports, and SDXL parameters.
- [`download_models.py`](download_models.py): Downloads Qwen2.5-3B, SDXL-Lightning 8-step, SDXL FP16-fix VAE, quantizes SDXL to `Q8_0` GGUF via `sd-cli -M convert`, and pre-caches `faster-whisper`.
- [`model_manager.py`](model_manager.py): Async GPU lock, `llama-server` lifecycle, OpenAI-compatible chat client, and mutually exclusive `sd-cli` image generation.
- [`speech_service.py`](speech_service.py): `ffmpeg` audio normalization and CPU `faster-whisper` transcription.
- [`app.py`](app.py): FastAPI server (`/`, `/api/status`, `/api/chat`, `/api/images/generate`, `/api/transcribe`, `/api/unload`) and static/generated file mounts.
- [`static/index.html`](static/index.html), [`static/styles.css`](static/styles.css), [`static/app.js`](static/app.js): LightPrompt studio & assistant UI matching the Figma specification plus microphone recording.
- [`tests/`](tests/): Pytest suite covering GPU mutual exclusion and API validation.
