# Cartoon Script Studio (OpenAI API + FastAPI)

One idea in, a structured short cartoon script out — split into scenes, settings, stage directions, and character dialogue lines, with single-scene rewriting that keeps every other scene intact.

## Features
- **Idea to Script (`POST /api/generate`)**: Calls the OpenAI Chat Completions API with strict `json_schema` structured outputs to generate 2–6 scenes with character lines and stage directions.
- **Single-Scene Rewrite (`POST /api/rewrite-scene`)**: Sends the full script as read-only context and rewrites only the selected scene; all other scenes are preserved unchanged.
- **Web UI & Export**: Dark single-page interface at `/` with per-scene rewrite notes and one-click Markdown / JSON export.
- **Demo Mode Fallback**: Runs locally without an API key for UI preview; set `OPENAI_API_KEY` to enable live OpenAI generation.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # add your OPENAI_API_KEY
uvicorn app:app --reload --port 8000
```
Open `http://127.0.0.1:8000`.

## Tests
```bash
pip install -r requirements-dev.txt
pytest -v
```
