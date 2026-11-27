"""Mutually exclusive GPU lifecycle manager for llama.cpp and stable-diffusion.cpp."""

from __future__ import annotations

import asyncio
import logging
import secrets
import shutil
import time
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from config import Settings

if TYPE_CHECKING:
    from speech_service import SpeechService

logger = logging.getLogger(__name__)

PROMPT_ASSISTANT_SYSTEM = (
    "You are LightPrompt's Prompt Assistant, helping users craft vivid, high-quality "
    "text-to-image prompts for SDXL. Keep responses concise and practical. "
    "When the user asks for an image prompt, describes an idea, or asks to revise or "
    "refine a visual scene, reply ONLY with a polished, standalone image prompt "
    "(1 to 3 sentences specifying subject, medium or style, lighting, composition, and mood) "
    "with no preamble, no bullet points, and no surrounding quotation marks. "
    "If the user greets you or asks a general question unrelated to generating a prompt, "
    "answer briefly and helpfully in 1 or 2 sentences."
)


class EngineError(Exception):
    """Error raised when an inference engine is missing, misconfigured, or fails."""

    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.status_code = status_code


def _clean_prompt_reply(text: str) -> str:
    cleaned = text.strip()
    if len(cleaned) >= 2 and (
        (cleaned.startswith('"') and cleaned.endswith('"'))
        or (cleaned.startswith("'") and cleaned.endswith("'"))
    ):
        cleaned = cleaned[1:-1].strip()
    return cleaned


class ModelManager:
    """Coordinates exclusive GPU execution between llama-server (LLM) and sd-cli (SDXL)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._gpu_lock = asyncio.Lock()
        self._llm_proc: asyncio.subprocess.Process | None = None
        self._llm_stderr_task: asyncio.Task[None] | None = None
        self._llm_stderr_tail: deque[str] = deque(maxlen=60)
        self._sd_proc: asyncio.subprocess.Process | None = None
        self._idle_task: asyncio.Task[None] | None = None
        self._active_engine: str = "idle"
        self._last_error: str | None = None

    @property
    def active_engine(self) -> str:
        if self._active_engine == "llm" and not self._is_llm_process_alive():
            return "idle"
        return self._active_engine

    @property
    def busy(self) -> bool:
        return self._gpu_lock.locked()

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def status_snapshot(self, speech_loaded: bool = False) -> dict[str, Any]:
        return {
            "active_engine": self.active_engine,
            "busy": self.busy,
            "last_error": self._last_error,
            "speech_loaded": speech_loaded,
            "image_config": {
                "width": self._settings.sd_width,
                "height": self._settings.sd_height,
                "steps": self._settings.sd_steps,
                "cfg_scale": self._settings.sd_cfg_scale,
            },
            "models": {
                "llm": {
                    "name": self._settings.llm_model_path.name,
                    "ready": self._settings.llm_model_path.exists(),
                },
                "sdxl": {
                    "name": self._settings.sdxl_model_path.name,
                    "ready": self._settings.sdxl_model_path.exists(),
                },
                "vae": {
                    "name": self._settings.sdxl_vae_path.name,
                    "ready": self._settings.sdxl_vae_path.exists(),
                },
                "whisper": {
                    "name": self._settings.whisper_model,
                    "ready": True,
                },
            },
        }

    def _is_llm_process_alive(self) -> bool:
        return self._llm_proc is not None and self._llm_proc.returncode is None

    def _cancel_idle_timer(self) -> None:
        if self._idle_task is not None and not self._idle_task.done():
            self._idle_task.cancel()
        self._idle_task = None

    def _schedule_idle_unload(self) -> None:
        self._cancel_idle_timer()
        timeout = self._settings.llm_idle_timeout_seconds
        if timeout <= 0:
            return

        async def _idle_watcher() -> None:
            try:
                await asyncio.sleep(timeout)
                async with self._gpu_lock:
                    if self._is_llm_process_alive():
                        logger.info("LLM idle timeout reached (%ss); unloading llama-server.", timeout)
                        await self.unload_llm()
            except asyncio.CancelledError:
                pass

        self._idle_task = asyncio.create_task(_idle_watcher())

    async def _drain_stderr(self, stream: asyncio.StreamReader | None) -> None:
        if stream is None:
            return
        try:
            while True:
                line = await stream.readline()
                if not line:
                    break
                decoded = line.decode("utf-8", errors="replace").rstrip()
                if decoded:
                    self._llm_stderr_tail.append(decoded)
        except asyncio.CancelledError:
            pass

    async def _terminate_process(self, proc: asyncio.subprocess.Process | None, name: str) -> None:
        if proc is None or proc.returncode is not None:
            return
        logger.info("Stopping %s (pid=%s)...", name, proc.pid)
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            logger.warning("%s did not exit on SIGTERM; sending SIGKILL.", name)
            proc.kill()
            await proc.wait()

    async def ensure_llm_running(self) -> None:
        """Start llama-server if needed and wait until /health responds 200."""
        if not self._settings.llm_model_path.exists():
            raise EngineError(
                f"LLM model file missing: {self._settings.llm_model_path}. Run download_models.py first.",
                status_code=503,
            )
        if not shutil.which(self._settings.llama_server_bin):
            raise EngineError(
                f"Required binary not found on PATH: {self._settings.llama_server_bin}",
                status_code=503,
            )

        health_url = f"http://{self._settings.llama_host}:{self._settings.llama_port}/health"

        if self._is_llm_process_alive():
            try:
                async with httpx.AsyncClient(timeout=2.0) as client:
                    resp = await client.get(health_url)
                if resp.status_code == 200:
                    self._active_engine = "llm"
                    self._schedule_idle_unload()
                    return
            except httpx.HTTPError:
                await self.unload_llm()

        self._cancel_idle_timer()
        self._llm_stderr_tail.clear()

        cmd = [
            self._settings.llama_server_bin,
            "-m",
            str(self._settings.llm_model_path),
            "--host",
            self._settings.llama_host,
            "--port",
            str(self._settings.llama_port),
            "-ngl",
            "99",
            "-c",
            "4096",
            "-fa",
            "on",
            "-np",
            "1",
        ]
        logger.info("Starting llama-server on %s:%s", self._settings.llama_host, self._settings.llama_port)
        self._llm_proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        self._llm_stderr_task = asyncio.create_task(self._drain_stderr(self._llm_proc.stderr))

        deadline = time.monotonic() + 45.0
        async with httpx.AsyncClient(timeout=2.0) as client:
            while time.monotonic() < deadline:
                if self._llm_proc.returncode is not None:
                    tail = "\n".join(self._llm_stderr_tail)
                    self._llm_proc = None
                    self._active_engine = "idle"
                    raise EngineError(f"llama-server exited prematurely: {tail}", status_code=500)
                try:
                    resp = await client.get(health_url)
                    if resp.status_code == 200:
                        self._active_engine = "llm"
                        self._last_error = None
                        self._schedule_idle_unload()
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.25)

        await self.unload_llm()
        raise EngineError("Timed out waiting for llama-server to become healthy.", status_code=504)

    async def unload_llm(self) -> None:
        """Stop llama-server and allow CUDA driver to reclaim VRAM."""
        self._cancel_idle_timer()
        proc = self._llm_proc
        stderr_task = self._llm_stderr_task
        self._llm_proc = None
        self._llm_stderr_task = None

        await self._terminate_process(proc, "llama-server")
        if stderr_task is not None and not stderr_task.done():
            stderr_task.cancel()
        if self._active_engine == "llm":
            self._active_engine = "idle"
        if proc is not None:
            await asyncio.sleep(0.3)

    async def chat(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        """Run an OpenAI-compatible chat completion against llama-server."""
        async with self._gpu_lock:
            self._last_error = None
            await self.ensure_llm_running()
            url = f"http://{self._settings.llama_host}:{self._settings.llama_port}/v1/chat/completions"
            payload = {
                "messages": [{"role": "system", "content": PROMPT_ASSISTANT_SYSTEM}, *messages],
                "temperature": 0.7,
                "top_p": 0.9,
                "max_tokens": 220,
            }
            try:
                async with httpx.AsyncClient(timeout=120.0) as client:
                    resp = await client.post(url, json=payload)
                    resp.raise_for_status()
                data = resp.json()
            except httpx.HTTPError as exc:
                self._last_error = f"LLM request failed: {exc}"
                raise EngineError(self._last_error, status_code=502) from exc

            choices = data.get("choices") or []
            content = ""
            if choices:
                content = (choices[0].get("message") or {}).get("content", "")
            reply = _clean_prompt_reply(content)
            if not reply:
                raise EngineError("Assistant returned an empty response.", status_code=502)

            self._schedule_idle_unload()
            return {
                "reply": reply,
                "model": self._settings.llm_model_path.name,
            }

    async def generate_image(
        self,
        prompt: str,
        seed: int | None = None,
        avoid_seed: int | None = None,
        speech_service: SpeechService | None = None,
    ) -> dict[str, Any]:
        """Unload LLM/STT, generate an image via sd-cli, and exit to free all VRAM."""
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            raise EngineError("Image prompt cannot be empty.", status_code=400)

        if not self._settings.sdxl_model_path.exists():
            raise EngineError(
                f"SDXL model file missing: {self._settings.sdxl_model_path}. Run download_models.py first.",
                status_code=503,
            )
        if not shutil.which(self._settings.sd_cli_bin):
            raise EngineError(
                f"Required binary not found on PATH: {self._settings.sd_cli_bin}",
                status_code=503,
            )

        async with self._gpu_lock:
            self._last_error = None
            await self.unload_llm()
            if speech_service is not None:
                await speech_service.unload()

            used_seed = seed
            if used_seed is None:
                for _ in range(5):
                    candidate = secrets.randbelow(2_147_483_647) + 1
                    if candidate != avoid_seed:
                        used_seed = candidate
                        break
                if used_seed is None:
                    used_seed = 1

            self._settings.generated_dir.mkdir(parents=True, exist_ok=True)
            filename = f"lightprompt_{int(time.time())}_{secrets.token_hex(4)}.png"
            output_path: Path = self._settings.generated_dir / filename

            cmd = [
                self._settings.sd_cli_bin,
                "-m",
                str(self._settings.sdxl_model_path),
                "-p",
                cleaned_prompt,
                "-W",
                str(self._settings.sd_width),
                "-H",
                str(self._settings.sd_height),
                "--steps",
                str(self._settings.sd_steps),
                "--cfg-scale",
                str(self._settings.sd_cfg_scale),
                "--sampling-method",
                self._settings.sd_sampler,
                "--scheduler",
                self._settings.sd_scheduler,
                "--seed",
                str(used_seed),
                "--vae-tiling",
                "--flash-attn",
                "off,diffusion=on",
                "-o",
                str(output_path),
            ]
            if self._settings.sdxl_vae_path.exists():
                cmd.extend(["--vae", str(self._settings.sdxl_vae_path)])
            if self._settings.sd_offload_to_cpu:
                cmd.append("--offload-to-cpu")

            self._active_engine = "sdxl"
            started = time.monotonic()
            logger.info(
                "Generating %sx%s SDXL image (steps=%s, seed=%s)...",
                self._settings.sd_width,
                self._settings.sd_height,
                self._settings.sd_steps,
                used_seed,
            )

            try:
                self._sd_proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    stdout_b, stderr_b = await asyncio.wait_for(
                        self._sd_proc.communicate(),
                        timeout=180.0,
                    )
                except asyncio.TimeoutError as exc:
                    await self._terminate_process(self._sd_proc, "sd-cli")
                    self._last_error = "SDXL generation timed out after 180 seconds."
                    raise EngineError(self._last_error, status_code=504) from exc

                if self._sd_proc.returncode != 0:
                    err_text = (stderr_b or stdout_b or b"").decode("utf-8", errors="replace")
                    tail = "\n".join(err_text.splitlines()[-12:])
                    self._last_error = f"SDXL generation failed: {tail}"
                    raise EngineError(self._last_error, status_code=500)

                if not output_path.exists() or output_path.stat().st_size == 0:
                    self._last_error = "SDXL completed without creating an output image."
                    raise EngineError(self._last_error, status_code=500)
            finally:
                self._sd_proc = None
                self._active_engine = "idle"

            elapsed = round(time.monotonic() - started, 2)
            return {
                "image_url": f"/generated/{filename}",
                "filename": filename,
                "prompt": cleaned_prompt,
                "seed": used_seed,
                "width": self._settings.sd_width,
                "height": self._settings.sd_height,
                "elapsed_seconds": elapsed,
            }

    async def unload_all(self, speech_service: SpeechService | None = None) -> None:
        """Explicitly unload all resident models to free RAM and VRAM."""
        async with self._gpu_lock:
            await self.unload_llm()
            if speech_service is not None:
                await speech_service.unload()

    async def shutdown(self, speech_service: SpeechService | None = None) -> None:
        """Terminate any managed subprocesses on application shutdown."""
        self._cancel_idle_timer()
        await self._terminate_process(self._sd_proc, "sd-cli")
        self._sd_proc = None
        await self.unload_llm()
        if speech_service is not None:
            await speech_service.unload()
