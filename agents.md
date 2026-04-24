# ProjectForge — Agent Context

This file is long-term memory for any AI agent continuing work on this project.
Update it whenever the architecture, conventions, or progress change.

---

## Project Purpose

ProjectForge is an **MCP (Model Context Protocol) server** that converts free-text
descriptions into validated, print-ready 3D STL mesh files using a four-step pipeline.
The server can be plugged directly into MCP-compatible clients such as Claude Desktop.

---

## Pipeline

```
text prompt
    │
    ▼  text_to_image   ── backends: basic | stable_diffusion | ollama
    │  (PNG generation)
    ▼  image_to_mesh   ── heightmap brightness → Z height, watertight solid
    │  (3D STL)
    ▼  optimize_mesh   ── trimesh repair passes + optional quadric simplification
    │  (repaired STL)
    ▼  validate_mesh   ── watertight, winding, volume, degenerate-face checks
       (printability report dict)
```

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Pipeline split into separate MCP tools | Clients can call individual steps; easier to swap backends |
| `basic` backend always available | No GPU/cloud dependency for quick iteration |
| Lazy imports in tool modules | Heavy deps (trimesh, Pillow, diffusers) only loaded when needed |
| Grayscale heightmap for mesh generation | Simple, deterministic, always produces a watertight solid |
| Graceful degradation in `ollama` backend | Falls back to `basic` if LLM returns no parseable shapes |

---

## File Map

```
ProjectForge/
├── mcp_server/
│   ├── __init__.py
│   ├── server.py               # FastMCP server; registers all four tools
│   └── tools/
│       ├── __init__.py
│       ├── text_to_image.py    # Step 1: basic / stable_diffusion / ollama
│       ├── image_to_mesh.py    # Step 2: heightmap → watertight STL
│       ├── optimize_mesh.py    # Step 3: repair + simplify
│       └── validate_mesh.py    # Step 4: printability checks
├── tests/
│   └── test_pipeline.py        # Smoke tests (all tools + full pipeline + ollama)
├── requirements.txt            # Core deps (mcp, Pillow, trimesh, numpy, …)
├── pyproject.toml              # Build config + optional dep groups
├── README.md                   # User-facing docs
├── plan.md                     # Phased development roadmap (THIS repo)
└── agents.md                   # This file
```

---

## Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `SD_MODEL_ID` | `runwayml/stable-diffusion-v1-5` | HuggingFace model for the `stable_diffusion` backend |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server base URL |
| `OLLAMA_MODEL` | `llama3.2` | Ollama model used for geometry description |

---

## Backend Summary — `text_to_image`

### `basic`
- Always available; no extra installs.
- Renders the prompt as text on a Pillow gradient canvas.
- Not suitable for complex 3D shapes; useful for pipeline smoke-tests.

### `stable_diffusion`
- Requires `pip install diffusers transformers accelerate torch`.
- Downloads `runwayml/stable-diffusion-v1-5` (~4 GB) on first run.
- A CUDA GPU with ≥ 6 GB VRAM is strongly recommended.

### `ollama`
- Requires a running Ollama instance (`ollama serve`) with at least one model pulled.
- Calls `POST {OLLAMA_HOST}/api/generate` with a structured JSON-format prompt.
- LLM returns a list of geometric shapes (circle, ellipse, rectangle) with height values.
- Shapes are rendered to a **grayscale heightmap PNG** via Pillow.
- Falls back to the `basic` renderer if the LLM returns no valid shapes.
- Raises `ConnectionError` with clear instructions if Ollama is unreachable.

---

## Phase Progress

| Phase | Status | Notes |
|-------|--------|-------|
| 1 — Core Enhancement | ✅ Complete | All tools implemented; `ollama` backend added |
| 2 — Enhanced Image Generation | 🔲 Planned | `sdapi`, `comfyui`, `stable-diffusion.cpp` backends |
| 3 — Advanced Mesh Processing | 🔲 Planned | PyMeshLab, PrusaSlicer integration |
| 4 — Deployment & UX | 🔲 Planned | Docker, web UI, cloud deployment |

See `plan.md` for the full detailed roadmap.

---

## Testing

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

Tests use **only** always-available deps (Pillow, trimesh, numpy).
Ollama tests mock `urllib.request.urlopen`; no live server needed.

---

## Conventions

- Tool modules live in `mcp_server/tools/`; each exports a single `run()` function.
- Heavy/optional imports are done **inside** functions (lazy import pattern).
- Tool return values are plain `dict` objects (JSON-serialisable).
- Error messages always include actionable instructions (e.g. `pip install …`).
- New backends in `text_to_image` follow the `_run_<name>` private-function pattern.
