from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from script_engine import (
    CartoonScript,
    DemoScriptGenerator,
    OpenAIScriptGenerator,
    ScriptGenerator,
    script_to_markdown,
    splice_rewritten_scene,
)

STATIC_DIR = Path(__file__).parent / "static"


class GenerateRequest(BaseModel):
    idea: str = Field(..., min_length=3, max_length=600)
    scene_count: int = Field(default=3, ge=2, le=6)
    tone: str = Field(default="playful", min_length=2, max_length=60)


class RewriteSceneRequest(BaseModel):
    script: CartoonScript
    scene_number: int = Field(..., ge=1)
    instruction: str = Field(default="", max_length=300)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    mode: Literal["openai", "demo"]
    model: str


def build_default_generator() -> ScriptGenerator:
    if os.getenv("OPENAI_API_KEY"):
        return OpenAIScriptGenerator()
    return DemoScriptGenerator()


def create_app(generator: ScriptGenerator | None = None) -> FastAPI:
    app = FastAPI(title="Cartoon Script Studio", version="1.0.0")
    active_generator = generator or build_default_generator()

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        model_name = getattr(active_generator, "model", "offline-demo")
        return HealthResponse(status="ok", mode=active_generator.mode, model=model_name)

    @app.post("/api/generate", response_model=CartoonScript)
    def generate_script(req: GenerateRequest) -> CartoonScript:
        try:
            return active_generator.generate(
                idea=req.idea.strip(),
                scene_count=req.scene_count,
                tone=req.tone.strip(),
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Generation failed: {exc}") from exc

    @app.post("/api/rewrite-scene", response_model=CartoonScript)
    def rewrite_scene(req: RewriteSceneRequest) -> CartoonScript:
        try:
            rewritten = active_generator.rewrite_scene(
                script=req.script,
                scene_number=req.scene_number,
                instruction=req.instruction.strip(),
            )
            return splice_rewritten_scene(req.script, rewritten)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Scene rewrite failed: {exc}") from exc

    @app.post("/api/export/markdown", response_class=PlainTextResponse)
    def export_markdown(script: CartoonScript) -> str:
        return script_to_markdown(script)

    return app


app = create_app()
