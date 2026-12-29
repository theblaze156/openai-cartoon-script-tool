from __future__ import annotations

import json
import os
from typing import Any, Literal, Protocol

from openai import OpenAI
from pydantic import BaseModel, Field


class DialogueLine(BaseModel):
    character: str = Field(..., min_length=1, max_length=60)
    direction: str = Field(default="", max_length=160)
    dialogue: str = Field(..., min_length=1, max_length=500)


class Scene(BaseModel):
    scene_number: int = Field(..., ge=1)
    title: str = Field(..., min_length=1, max_length=120)
    setting: str = Field(..., min_length=1, max_length=240)
    lines: list[DialogueLine] = Field(..., min_length=1)


class CartoonScript(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    idea: str = Field(..., min_length=1, max_length=600)
    tone: str = Field(default="playful", max_length=60)
    scenes: list[Scene] = Field(..., min_length=1)
    mode: Literal["openai", "demo"] = "openai"


class ScriptGenerator(Protocol):
    mode: Literal["openai", "demo"]

    def generate(self, idea: str, scene_count: int, tone: str) -> CartoonScript: ...

    def rewrite_scene(
        self, script: CartoonScript, scene_number: int, instruction: str
    ) -> Scene: ...


_LINE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "character": {"type": "string"},
        "direction": {"type": "string"},
        "dialogue": {"type": "string"},
    },
    "required": ["character", "direction", "dialogue"],
}

_SCENE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "scene_number": {"type": "integer"},
        "title": {"type": "string"},
        "setting": {"type": "string"},
        "lines": {"type": "array", "items": _LINE_SCHEMA},
    },
    "required": ["scene_number", "title", "setting", "lines"],
}

_FULL_SCRIPT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "title": {"type": "string"},
        "scenes": {"type": "array", "items": _SCENE_SCHEMA},
    },
    "required": ["title", "scenes"],
}


class OpenAIScriptGenerator:
    mode: Literal["openai", "demo"] = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        if client is not None:
            self.client = client
        else:
            key = api_key or os.getenv("OPENAI_API_KEY")
            if not key:
                raise RuntimeError("OPENAI_API_KEY is required for OpenAIScriptGenerator")
            self.client = OpenAI(api_key=key)

    def generate(self, idea: str, scene_count: int, tone: str) -> CartoonScript:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.8,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You write short, punchy animated cartoon scripts. "
                        "Return structured scenes with vivid visual settings, brief stage directions, "
                        "and snappy character dialogue lines."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Turn this idea into a {scene_count}-scene cartoon script.\n"
                        f"Idea: {idea}\n"
                        f"Tone: {tone}\n"
                        "Each scene must have 3 to 5 dialogue lines and sequential scene_number starting at 1."
                    ),
                },
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "cartoon_script",
                    "strict": True,
                    "schema": _FULL_SCRIPT_SCHEMA,
                },
            },
        )
        raw = response.choices[0].message.content
        if not raw:
            raise RuntimeError("OpenAI returned an empty script response")
        payload = json.loads(raw)
        scenes = [
            Scene(
                scene_number=idx,
                title=s["title"],
                setting=s["setting"],
                lines=[DialogueLine(**ln) for ln in s["lines"]],
            )
            for idx, s in enumerate(payload["scenes"], start=1)
        ]
        return CartoonScript(
            title=payload["title"],
            idea=idea,
            tone=tone,
            scenes=scenes,
            mode="openai",
        )

    def rewrite_scene(
        self, script: CartoonScript, scene_number: int, instruction: str
    ) -> Scene:
        target = next((s for s in script.scenes if s.scene_number == scene_number), None)
        if target is None:
            raise LookupError(f"Scene {scene_number} not found")

        context_summary = [
            {
                "scene_number": s.scene_number,
                "title": s.title,
                "setting": s.setting,
                "lines": [ln.model_dump() for ln in s.lines],
            }
            for s in script.scenes
        ]

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.85,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You rewrite exactly ONE scene of a short cartoon script while preserving "
                        "continuity with the surrounding scenes. Return only the rewritten scene."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Script title: {script.title}\n"
                        f"Original idea: {script.idea}\n"
                        f"Tone: {script.tone}\n"
                        f"Full script context (read-only): {json.dumps(context_summary, ensure_ascii=False)}\n\n"
                        f"Rewrite ONLY scene {scene_number}.\n"
                        f"Rewrite instruction: {instruction or 'Make the beat sharper and funnier while keeping continuity.'}"
                    ),
                },
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "rewritten_scene",
                    "strict": True,
                    "schema": _SCENE_SCHEMA,
                },
            },
        )
        raw = response.choices[0].message.content
        if not raw:
            raise RuntimeError("OpenAI returned an empty scene rewrite response")
        payload = json.loads(raw)
        return Scene(
            scene_number=scene_number,
            title=payload["title"],
            setting=payload["setting"],
            lines=[DialogueLine(**ln) for ln in payload["lines"]],
        )


class DemoScriptGenerator:
    """Offline preview generator used only when OPENAI_API_KEY is not configured."""

    mode: Literal["openai", "demo"] = "demo"

    def generate(self, idea: str, scene_count: int, tone: str) -> CartoonScript:
        short_idea = idea.strip().rstrip(".")
        templates = [
            (
                "The Spark",
                "INT. SUNNY WORKSHOP - DAY. Blueprints flutter off a cluttered table.",
                [
                    DialogueLine(character="MILO", direction="waves a glowing wrench", dialogue=f"Okay, hear me out: {short_idea}!"),
                    DialogueLine(character="PIP", direction="squints over giant goggles", dialogue="That sounds either brilliant or a fire-code violation."),
                    DialogueLine(character="MILO", direction="grins", dialogue="Why can't it be both?"),
                ],
            ),
            (
                "The Twist",
                "EXT. TOWN SQUARE - MOMENTS LATER. A crowd gathers as gears start whirring.",
                [
                    DialogueLine(character="PIP", direction="checks a bouncing gauge", dialogue="Uh, Milo, the dial just passed 'probably fine'."),
                    DialogueLine(character="MAYOR", direction="leans in with a megaphone", dialogue="Is this supposed to be levitating my hat?"),
                    DialogueLine(character="MILO", direction="taps the panel twice", dialogue="Totally intentional. Watch the next part!"),
                ],
            ),
            (
                "The Payoff",
                "EXT. ROOFTOP OVERLOOK - SUNSET. Confetti settles across the neighborhood.",
                [
                    DialogueLine(character="PIP", direction="catches a floating gear", dialogue="Wait... it actually worked?"),
                    DialogueLine(character="MILO", direction="dusts off his hands", dialogue=f"Never doubt a {tone} plan."),
                    DialogueLine(character="MAYOR", direction="straightens hat", dialogue="Same time next Tuesday?"),
                ],
            ),
            (
                "The Encore",
                "INT. SUNNY WORKSHOP - NIGHT. One tiny red button blinks on the desk.",
                [
                    DialogueLine(character="PIP", direction="points nervously", dialogue="Please tell me you unplugged the prototype."),
                    DialogueLine(character="MILO", direction="freezes mid-sip", dialogue="Define 'unplugged'."),
                    DialogueLine(character="PIP", direction="sighs and grabs helmet", dialogue="I'll get the fire extinguisher."),
                ],
            ),
        ]
        scenes: list[Scene] = []
        for idx in range(1, scene_count + 1):
            t_title, t_setting, t_lines = templates[(idx - 1) % len(templates)]
            scenes.append(
                Scene(
                    scene_number=idx,
                    title=t_title if idx <= len(templates) else f"{t_title} (Part {idx})",
                    setting=t_setting,
                    lines=t_lines,
                )
            )
        return CartoonScript(
            title=f"{short_idea[:42].strip()} - Short",
            idea=idea,
            tone=tone,
            scenes=scenes,
            mode="demo",
        )

    def rewrite_scene(
        self, script: CartoonScript, scene_number: int, instruction: str
    ) -> Scene:
        target = next((s for s in script.scenes if s.scene_number == scene_number), None)
        if target is None:
            raise LookupError(f"Scene {scene_number} not found")
        note = instruction.strip() or "Fresh comedic beat"
        return Scene(
            scene_number=scene_number,
            title=f"{target.title} (Revised)",
            setting=f"{target.setting} [Revision focus: {note}]",
            lines=[
                DialogueLine(
                    character="PIP",
                    direction="raises an eyebrow",
                    dialogue=f"Hold on - let's try this with a new angle: {note}.",
                ),
                DialogueLine(
                    character="MILO",
                    direction="snaps fingers",
                    dialogue=f"Way better. Keep the rest of '{script.title}' exactly as is!",
                ),
                DialogueLine(
                    character="PIP",
                    direction="nods",
                    dialogue="Scene locked. Moving on.",
                ),
            ],
        )


def splice_rewritten_scene(script: CartoonScript, rewritten: Scene) -> CartoonScript:
    """Replace only the matching scene_number while keeping every other scene identical."""
    found = False
    new_scenes: list[Scene] = []
    for scene in script.scenes:
        if scene.scene_number == rewritten.scene_number:
            new_scenes.append(rewritten)
            found = True
        else:
            new_scenes.append(scene.model_copy(deep=True))
    if not found:
        raise LookupError(f"Scene {rewritten.scene_number} not found")
    return script.model_copy(update={"scenes": new_scenes})


def script_to_markdown(script: CartoonScript) -> str:
    parts = [f"# {script.title}", "", f"*Idea:* {script.idea}  ", f"*Tone:* {script.tone}", ""]
    for scene in script.scenes:
        parts.append(f"## Scene {scene.scene_number}: {scene.title}")
        parts.append(f"_{scene.setting}_")
        parts.append("")
        for line in scene.lines:
            direction = f" ({line.direction})" if line.direction else ""
            parts.append(f"**{line.character}**{direction}: {line.dialogue}")
        parts.append("")
    return "\n".join(parts).strip() + "\n"
