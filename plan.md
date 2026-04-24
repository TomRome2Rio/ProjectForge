# ProjectForge — Development Plan

## Project Goal

Build a **Model Context Protocol (MCP) server** that converts a free-text description
into a validated, print-ready 3D STL file using a four-step pipeline:

```
text prompt  ──▶  2-D PNG  ──▶  3-D STL  ──▶  optimised STL  ──▶  printability report
             text_to_image   image_to_mesh   optimize_mesh       validate_mesh
```

---

## Phase 1 — Core Enhancement ✅

Goal: Establish a fully working scaffold with a range of locally-runnable backends.

- [x] Scaffold MCP server with four pipeline tools
- [x] `text_to_image` — `basic` backend (Pillow gradient, no extra deps)
- [x] `text_to_image` — `stable_diffusion` backend (diffusers + torch, GPU recommended)
- [x] `image_to_mesh` — heightmap extrusion to watertight STL
- [x] `optimize_mesh` — trimesh repair passes + optional quadric simplification
- [x] `validate_mesh` — watertight, winding, volume, degenerate-face checks
- [x] Smoke-test suite covering all four tools and the full pipeline
- [x] `plan.md` and `agents.md` for project continuity
- [x] `text_to_image` — `ollama` backend
      - Calls a locally-running Ollama LLM to decompose the prompt into geometric
        primitives (circle, ellipse, rectangle) with per-shape height values.
      - Renders the geometry as a **grayscale heightmap PNG** (brightness = Z height).
      - No GPU required; any Ollama-compatible model works (e.g. `llama3.2`).
      - Gracefully falls back to the `basic` renderer when Ollama returns no shapes.
      - Raises a clear `ConnectionError` when the Ollama server is unreachable.
      - Configurable via `OLLAMA_HOST` and `OLLAMA_MODEL` environment variables.

---

## Phase 2 — Enhanced Image Generation

Goal: Higher-quality source images for better-defined 3D shapes.

- [ ] `text_to_image` — `sdapi` backend (calls Automatic1111/SD WebUI REST API at
      `localhost:7860`; no Python ML libs needed, just a running WebUI instance)
- [ ] `text_to_image` — `comfyui` backend (ComfyUI REST API at `localhost:8188`)
- [ ] Prompt-enhancement step: use Ollama to expand a short prompt into a rich SD
      prompt before calling the `stable_diffusion` or `sdapi` backend
- [ ] `stable-diffusion.cpp` subprocess backend (C++ binary, lighter-weight than
      diffusers; no Python deps beyond stdlib)

---

## Phase 3 — Advanced Mesh Processing

Goal: Production-quality mesh output with professional analysis.

- [ ] `optimize_mesh` — PyMeshLab integration
      - Isotropic remeshing
      - Minimum wall-thickness analysis
      - Advanced hole-filling strategies
- [ ] `validate_mesh` — slicer integration
      - PrusaSlicer CLI (`prusa-slicer --info`) for wall-thickness and overhang checks
      - Cura-based layer-count and support-volume estimation
- [ ] Optional multi-body / assembly support in `image_to_mesh`

---

## Phase 4 — Deployment & UX

Goal: Easy to install, easy to run, easy to share.

- [ ] Docker image with all core dependencies pre-installed
- [ ] Web UI (e.g. Gradio or Streamlit) for interactive pipeline exploration
- [ ] HuggingFace Spaces or similar cloud deployment option
- [ ] SDF / voxel-based mesh generation (alternative to heightmap, for fully 3D shapes)
- [ ] Configuration file (`config.toml`) as an alternative to environment variables
