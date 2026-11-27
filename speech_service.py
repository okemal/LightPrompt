"""Local CPU speech-to-text adapter using ffmpeg and faster-whisper."""

from __future__ import annotations

import asyncio
import gc
import logging
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

from config import Settings

logger = logging.getLogger(__name__)

MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MiB


class SpeechError(Exception):
    """Domain error raised when audio validation or transcription fails."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class SpeechService:
    """CPU-only Whisper transcription with lazy loading and explicit unload."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model: WhisperModel | None = None
        self._lock = asyncio.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    async def unload(self) -> None:
        """Release the Whisper model from system RAM."""
        async with self._lock:
            if self._model is not None:
                self._model = None
                gc.collect()
                logger.info("Unloaded Whisper STT model from RAM.")

    def _ensure_model_sync(self) -> WhisperModel:
        if self._model is None:
            logger.info("Loading faster-whisper '%s' on CPU (int8)...", self._settings.whisper_model)
            self._model = WhisperModel(
                self._settings.whisper_model,
                device="cpu",
                compute_type="int8",
            )
        return self._model

    def _convert_to_wav_sync(self, input_path: Path, wav_path: Path) -> None:
        cmd = [
            self._settings.ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ]
        try:
            subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=20,
                check=True,
            )
        except FileNotFoundError as exc:
            raise SpeechError("ffmpeg is not installed on PATH.", status_code=503) from exc
        except subprocess.TimeoutExpired as exc:
            raise SpeechError("Audio conversion timed out.", status_code=504) from exc
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or "").strip()
            logger.warning("ffmpeg conversion failed: %s", detail)
            raise SpeechError("Could not decode the recorded audio.", status_code=400) from exc

    def _transcribe_wav_sync(self, wav_path: Path) -> tuple[str, str]:
        with wave.open(str(wav_path), "rb") as wav:
            pcm = wav.readframes(wav.getnframes())
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if audio.size == 0:
            return "", "en"

        model = self._ensure_model_sync()
        segments, info = model.transcribe(
            audio,
            vad_filter=True,
            beam_size=3,
        )
        parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
        return " ".join(parts).strip(), (info.language or "en")

    async def transcribe_bytes(
        self,
        audio_bytes: bytes,
        content_type: str | None = None,
        filename: str | None = None,
    ) -> dict[str, str]:
        """Convert uploaded browser audio to 16 kHz mono WAV and transcribe on CPU."""
        if not audio_bytes:
            raise SpeechError("No audio data received.", status_code=400)
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise SpeechError("Audio clip exceeds the 10 MB limit.", status_code=413)

        suffix = ".webm"
        if filename and "." in filename:
            ext = Path(filename).suffix.lower()
            if ext in {".wav", ".webm", ".ogg", ".oga", ".mp4", ".m4a", ".mp3"}:
                suffix = ext
        elif content_type:
            lowered = content_type.lower()
            if "ogg" in lowered:
                suffix = ".ogg"
            elif "wav" in lowered:
                suffix = ".wav"
            elif "mp4" in lowered or "m4a" in lowered:
                suffix = ".mp4"

        with tempfile.TemporaryDirectory(prefix="lightprompt_stt_") as tmpdir:
            tmp = Path(tmpdir)
            raw_path = tmp / f"input{suffix}"
            wav_path = tmp / "audio.wav"
            raw_path.write_bytes(audio_bytes)

            await asyncio.to_thread(self._convert_to_wav_sync, raw_path, wav_path)

            async with self._lock:
                text, language = await asyncio.to_thread(self._transcribe_wav_sync, wav_path)

        return {"text": text, "language": language}
