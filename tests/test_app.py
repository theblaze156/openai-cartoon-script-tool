import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app import create_app
from script_engine import DemoScriptGenerator, OpenAIScriptGenerator


class FakeOpenAIClient:
    """Captures exact OpenAI SDK calls and returns deterministic strict-JSON payloads."""

    def __init__(self, responses: list[str] | None = None, error: Exception | None = None):
        self.calls: list[dict] = []
        self._responses = list(responses or [])
        self._error = error
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        content = self._responses.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


def test_openai_generate_and_single_scene_rewrite_keeps_other_scenes_unchanged():
    generated_payload = json.dumps(
        {
            "title": "Toaster Time Machine",
            "scenes": [
                {
                    "scene_number": 1,
                    "title": "Morning Toast",
                    "setting": "INT. KITCHEN - DAY",
                    "lines": [
                        {"character": "CAT", "direction": "yawns", "dialogue": "Why is the toaster humming?"},
                        {"character": "DOG", "direction": "backs away", "dialogue": "That is definitely not rye bread."},
                    ],
                },
                {
                    "scene_number": 2,
                    "title": "Jurassic Breakfast",
                    "setting": "EXT. JUNGLE - CRETACEOUS",
                    "lines": [
                        {"character": "CAT", "direction": "blinks", "dialogue": "Okay, setting four is too high."},
                        {"character": "T-REX", "direction": "sniffs", "dialogue": "Is that cinnamon?"},
                    ],
                },
                {
                    "scene_number": 3,
                    "title": "Back Home",
                    "setting": "INT. KITCHEN - DAY",
                    "lines": [
                        {"character": "DOG", "direction": "unplugs cord", "dialogue": "Cereal tomorrow."},
                    ],
                },
            ],
        }
    )
    rewritten_scene_2 = json.dumps(
        {
            "scene_number": 2,
            "title": "Disco Era Detour",
            "setting": "INT. ROLLER RINK - 1978",
            "lines": [
                {"character": "CAT", "direction": "puts on skates", "dialogue": "Much better than dinosaurs."},
                {"character": "DOG", "direction": "spins", "dialogue": "Hit the eject lever!"},
            ],
        }
    )

    fake = FakeOpenAIClient([generated_payload, rewritten_scene_2])
    gen = OpenAIScriptGenerator(model="gpt-4o-mini", client=fake)
    client = TestClient(create_app(gen))

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "mode": "openai", "model": "gpt-4o-mini"}

    res = client.post(
        "/api/generate",
        json={"idea": "A cat builds a time machine from a toaster", "scene_count": 3, "tone": "slapstick"},
    )
    assert res.status_code == 200
    script = res.json()
    assert script["title"] == "Toaster Time Machine"
    assert len(script["scenes"]) == 3
    assert fake.calls[0]["response_format"]["type"] == "json_schema"
    assert fake.calls[0]["response_format"]["json_schema"]["strict"] is True

    rw = client.post(
        "/api/rewrite-scene",
        json={"script": script, "scene_number": 2, "instruction": "Swap dinosaurs for a 1970s disco rink"},
    )
    assert rw.status_code == 200
    updated = rw.json()
    assert updated["scenes"][0] == script["scenes"][0]
    assert updated["scenes"][2] == script["scenes"][2]
    assert updated["scenes"][1]["title"] == "Disco Era Detour"
    assert updated["scenes"][1]["scene_number"] == 2
    assert "Swap dinosaurs for a 1970s disco rink" in fake.calls[1]["messages"][1]["content"]


def test_openai_error_is_surfaced_as_502():
    fake = FakeOpenAIClient(error=RuntimeError("rate limit exceeded"))
    gen = OpenAIScriptGenerator(model="gpt-4o-mini", client=fake)
    client = TestClient(create_app(gen))

    res = client.post("/api/generate", json={"idea": "A robot opens a bakery", "scene_count": 2})
    assert res.status_code == 502
    assert "rate limit exceeded" in res.json()["detail"]


def test_demo_mode_generate_rewrite_and_markdown_export():
    client = TestClient(create_app(DemoScriptGenerator()))

    home = client.get("/")
    assert home.status_code == 200
    assert "Cartoon Script Studio" in home.text

    gen_res = client.post("/api/generate", json={"idea": "Pigeon becomes mayor", "scene_count": 3, "tone": "witty"})
    assert gen_res.status_code == 200
    script = gen_res.json()
    assert script["mode"] == "demo"
    assert len(script["scenes"]) == 3

    rw_res = client.post(
        "/api/rewrite-scene",
        json={"script": script, "scene_number": 1, "instruction": "Add a dramatic trumpet fanfare"},
    )
    assert rw_res.status_code == 200
    updated = rw_res.json()
    assert updated["scenes"][1] == script["scenes"][1]
    assert updated["scenes"][2] == script["scenes"][2]
    assert "trumpet fanfare" in updated["scenes"][0]["setting"]

    md_res = client.post("/api/export/markdown", json=updated)
    assert md_res.status_code == 200
    assert "## Scene 1:" in md_res.text
    assert "## Scene 3:" in md_res.text


def test_rewrite_missing_scene_returns_404_and_validation_rejects_bad_input():
    client = TestClient(create_app(DemoScriptGenerator()))
    bad = client.post("/api/generate", json={"idea": "hi", "scene_count": 3})
    assert bad.status_code == 422

    script = client.post("/api/generate", json={"idea": "Squirrel heist", "scene_count": 2}).json()
    missing = client.post("/api/rewrite-scene", json={"script": script, "scene_number": 9})
    assert missing.status_code == 404
