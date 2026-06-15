# local-jarvis

A local voice assistant powered by the Groq API (OpenAI-compatible) with tool
use and persistent conversation memory.

> **Status:** scaffold only. The structure, imports, and docstrings are in
> place; the actual logic is left as `TODO`/`NotImplementedError` placeholders.

## Features (planned)

- **Conversational REPL** — talk to the assistant from your terminal.
- **Tool use** — the model can call local tools:
  - `weather` — current weather lookup.
  - `system_info` — time, date, battery, and volume.
  - `notes` — save and retrieve personal notes.
- **Memory** — past exchanges are embedded into a ChromaDB vector store so the
  assistant can recall relevant context.

## Project layout

```
local-jarvis/
├── main.py              # Entry point — terminal REPL loop
├── agent/
│   ├── llm.py           # LLM client (Groq API with tool use — OpenAI-compatible)
│   ├── tools.py         # Tool registry and execution
│   └── memory.py        # ChromaDB vector store for conversation memory
├── tools/
│   ├── weather.py       # Weather lookup tool
│   ├── system_info.py   # System time, date, battery, volume
│   └── notes.py         # Save/retrieve personal notes
├── config.py            # API keys from env vars, model config
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Setup

```bash
# 1. (Optional) create / activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure API keys
cp .env.example .env             # then edit .env and add your GROQ_API_KEY
```

## Usage

```bash
python main.py
```

Type a message and press Enter. Type `exit` or `quit` (or press Ctrl+C / Ctrl+D)
to leave.

## Configuration

All configuration is read from environment variables (see `.env.example`):

| Variable             | Description                                  | Default                      |
|----------------------|----------------------------------------------|------------------------------|
| `GROQ_API_KEY`       | **Required.** Groq API key (`gsk_...`).      | —                            |
| `WEATHER_API_KEY`    | API key for the weather tool.                | —                            |
| `JARVIS_MODEL`       | Groq model ID.                               | `llama-3.3-70b-versatile`    |
| `JARVIS_MAX_TOKENS`  | Max tokens per response.                      | `1024`                       |
| `JARVIS_TEMPERATURE` | Sampling temperature.                         | `1.0`                        |
| `JARVIS_CHROMA_DIR`  | ChromaDB persistence directory.               | `./data/chroma_db`           |
| `JARVIS_NOTES_PATH`  | Notes storage file.                           | `./notes.json`               |
```
