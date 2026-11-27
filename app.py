"""FastAPI backend serving the LightPrompt studio UI and local AI endpoints."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import Settings, get_settings
from model_manager import EngineError, ModelManager
from speech_service import SpeechError, SpeechService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=40)


class GenerateImageRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1200)
    seed: int | None = Field(default=None, ge=1, le=2_147_483_647)
    avoid_seed: int | None = Field(default=None, ge=1, le=2_147_483_647)


def create_app(
    settings: Settings | None = None,
    model_manager: ModelManager | None = None,
    speech_service: SpeechService | None = None,
) -> FastAPI:
    """Create and configure the LightPrompt FastAPI application."""
    cfg = settings or get_settings()
    cfg.generated_dir.mkdir(parents=True, exist_ok=True)
    cfg.static_dir.mkdir(parents=True, exist_ok=True)

    mgr = model_manager or ModelManager(cfg)
    stt = speech_service or SpeechService(cfg)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.settings = cfg
        application.state.model_manager = mgr
        application.state.speech_service = stt
        try:
            yield
        finally:
            await mgr.shutdown(stt)

    application = FastAPI(title="LightPrompt", lifespan=lifespan)

    @application.exception_handler(EngineError)
    async def _handle_engine_error(_request: Request, exc: EngineError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    @application.exception_handler(SpeechError)
    async def _handle_speech_error(_request: Request, exc: SpeechError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    @application.get("/")
    async def index() -> FileResponse:
        index_path = cfg.static_dir / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(index_path)

    @application.get("/api/status")
    async def get_status() -> dict:
        return mgr.status_snapshot(speech_loaded=stt.loaded)

    @application.post("/api/chat")
    async def chat(payload: ChatRequest) -> dict:
        messages = [
            {"role": msg.role, "content": msg.content.strip()}
            for msg in payload.messages
            if msg.content.strip()
        ]
        if not messages:
            raise HTTPException(status_code=400, detail="Messages cannot be empty.")
        return await mgr.chat(messages)

    @application.post("/api/images/generate")
    async def generate_image(payload: GenerateImageRequest) -> dict:
        prompt = payload.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="Image prompt cannot be empty.")
        return await mgr.generate_image(
            prompt=prompt,
            seed=payload.seed,
            avoid_seed=payload.avoid_seed,
            speech_service=stt,
        )

    @application.post("/api/transcribe")
    async def transcribe(audio: UploadFile = File(...)) -> dict:
        raw = await audio.read()
        return await stt.transcribe_bytes(
            audio_bytes=raw,
            content_type=audio.content_type,
            filename=audio.filename,
        )

    @application.post("/api/unload")
    async def unload() -> dict:
        await mgr.unload_all(stt)
        return mgr.status_snapshot(speech_loaded=stt.loaded)

    application.mount("/static", StaticFiles(directory=str(cfg.static_dir)), name="static")
    application.mount("/generated", StaticFiles(directory=str(cfg.generated_dir)), name="generated")
    return application


app = create_app()
