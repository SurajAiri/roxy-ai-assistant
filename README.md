# Roxy AI Assistant

Real‑time, voice‑first AI assistant that listens, thinks, and speaks. Roxy runs a live audio loop with speech activity detection, transcribes your voice on‑device, calls an LLM (with tool use via MCP), and responds using low‑latency TTS with optional echo cancellation for full‑duplex conversations.

## Highlights

- Always‑on voice loop with robust VAD (Silero)
- Fast, accurate transcription (Faster‑Whisper, CPU‑friendly)
- Tool‑using LLM agent (LangChain + LangGraph) with MCP tools via FastMCP
- Real‑time TTS streaming (Kokoro) with optional Piper voices available
- Acoustic echo cancellation (AEC) to reduce feedback while speaking
- Modular components: swap VAD, STT, TTS, or LLM with minimal changes

## Demo workflow

Audio (mic) → VAD (speech detection) → buffer → STT (Faster‑Whisper) → LLM Agent (LangChain + MCP tools) → TTS (Kokoro) → Audio (speaker)

See the simple diagram in `docs/architecture.md`.

## Requirements

- macOS, Linux, or Windows with microphone and speakers
- Python 3.11+
- Internet access for the LLM provider (default: Groq via LangChain)
- On macOS: grant microphone permission to your terminal/IDE (System Settings → Privacy & Security → Microphone)

Optional but recommended:

- GROQ_API_KEY (for the default Groq model). Other providers can be used via LangChain if you adapt the model string and env vars.

## Installation

Create a virtual environment and install the package along with its dependencies.

```bash
# 1) Create and activate a virtual environment (macOS/zsh)
python3.11 -m venv .venv
source .venv/bin/activate

# 2) Upgrade pip (pip >= 25.2 is recommended by this project)
pip install -U pip

# 3) Install the package
pip install -e .

# (Optional) Install dev tools (ruff, jupyter) using pip's group support
pip install . -G dev
```

### Environment variables

Create a `.env` file in the project root (or export variables in your shell). The LLM in this project defaults to Groq via LangChain, so you’ll typically need:

```bash
echo "GROQ_API_KEY=your_groq_api_key" > .env
```

If you switch to another provider, set the corresponding API key(s) expected by LangChain.

## Quick start

Run the assistant module. It will initialize the LLM and start the audio loop. Speak to your microphone; Roxy will detect speech, think, and respond with TTS. Press Ctrl+C to stop.

```bash
python -m roxy_ai_assistant
```

On first run, macOS may prompt for microphone access. If you don’t hear audio or the mic isn’t detected, see Troubleshooting below.

## How it works

Core runtime is orchestrated by `ProcessManager`:

- `sounddevice.InputStream` captures 16 kHz mono audio frames
- `SileroVADModel` flags regions with speech vs. silence
- Buffered voice segments are sent to `FasterWhisperTranscriber` for text
- Prompts are passed to `LLMAgent` (LangChain + LangGraph) which can call MCP tools
- The reply is spoken via `KokoroTTSRealtime` streaming TTS
- `AEC` attempts to cancel speaker echo from the mic stream during playback

Key modules:

- `src/roxy_ai_assistant/process_manager.py` – end‑to‑end audio/LLM/TTS loop
- `src/roxy_ai_assistant/audio/transcriber.py` – Faster‑Whisper wrapper
- `src/roxy_ai_assistant/audio/vad.py` – Silero VAD wrapper
- `src/roxy_ai_assistant/audio/kokoro_tts.py` – real‑time Kokoro TTS streaming
- `src/roxy_ai_assistant/audio/aec.py` – acoustic echo cancellation
- `src/roxy_ai_assistant/llm/agent.py` – LangChain+LangGraph ReAct agent with MCP tools
- `src/roxy_ai_assistant/__main__.py` – module entry point used by `python -m`

## MCP tools (Model Context Protocol)

The LLM agent can call tools exposed by MCP servers. This repo ships a simple example in `mcp/general_mcp.py` with a `get_current_datetime` tool using FastMCP. The default entry point (`__main__.py`) launches that MCP server over stdio and registers it with the agent.

To add or change tools, edit `src/roxy_ai_assistant/__main__.py` and update the `mcp_address` mapping. Example:

```python
mcp_address = {
		"general_mcp": {
				"transport": "stdio",
				"command": "python",
				"args": ["/absolute/path/to/your/mcp_server.py"],
		},
		# Example of an HTTP MCP server
		# "math": {
		#     "transport": "streamable_http",
		#     "url": "http://localhost:8000/mcp",
		# },
}
```

At runtime, the agent discovers these tools and can use them during reasoning (ReAct) via LangChain/LangGraph.

## Configuration tips

- Model selection: `LLMAgent.initialize(llm_model: str)` accepts a LangChain model id. The default is `"groq:openai/gpt-oss-20b"`. You can pass another model id if you adjust `__main__.py` or your own entry script and supply the necessary API keys.
- Sample rates and block sizes: The input stream uses 16 kHz mono and a blocksize of 512 samples by default. Change these in `ProcessManager.start()` if needed.
- TTS: Kokoro is the default for low‑latency responses. Experimental Piper voices are included in `artifacts/piper_voice/` and explored in notebooks; you can integrate Piper in place of Kokoro if desired.

## Notebooks and docs

Explore and experiment with individual components in `notebooks/`:

- `notebooks/piper_tts.py`, `notebooks/kokoro_tts_basic.py` – TTS experiments
- `notebooks/realtime_tts.py` – streaming TTS patterns
- `notebooks/vad/` and `notebooks/faster_whisper_transcriber.py` – VAD/STT checks
- `notebooks/mcp/` – MCP client/server experiments

Additional docs:

- `docs/architecture.md` – high‑level data flow
- `docs/tts_options.md` – overview of lightweight TTS options and trade‑offs

## Troubleshooting

- No microphone detected / permission denied (macOS):
  - System Settings → Privacy & Security → Microphone → enable access for your terminal/IDE
  - Restart the app after granting access
- No default input device: configure your input/output in the OS sound settings; alternatively, set the device in the `sounddevice.InputStream` constructor in `ProcessManager.start()`.
- Choppy or delayed TTS: reduce `frame_size` in `KokoroTTSRealtime.__speak` for snappier interruption; ensure CPU isn’t saturated by STT.
- High feedback/echo: keep speakers quiet or use headphones; AEC helps but is not perfect and depends on device/driver support.
- STT model performance: change Faster‑Whisper model size in `FasterWhisperTranscriber(model=...)` (e.g., `small.en`, `medium.en`) for accuracy vs. speed.

## Development

- Code style: ruff config is in `ruff.toml`. You can install dev deps with `pip install . -G dev` and run `ruff` locally.
- Python version: 3.11+
- Tests: `tests/` currently contains scaffolding; contributions welcome.

## License

This project is licensed under the MIT License. See the [LICENSE](./LICENSE) file for details.

## Acknowledgements

- Faster‑Whisper (CTranslate2)
- Silero VAD
- Kokoro TTS
- LangChain + LangGraph
- FastMCP (MCP tools)
