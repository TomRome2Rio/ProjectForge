# ProjectForge

A **Model Context Protocol (MCP) server** that turns a text prompt into a
validated, print-ready 3-D STL file in four steps:

```
text prompt  ──▶  2-D PNG  ──▶  3-D STL  ──▶  optimised STL  ──▶  printability report
             text_to_image   image_to_mesh   optimize_mesh       validate_mesh
```

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Pipeline Overview](#pipeline-overview)
3. [Installation](#installation)
4. [Running the Server](#running-the-server)
5. [Tool Reference](#tool-reference)
   - [text_to_image](#text_to_image)
   - [image_to_mesh](#image_to_mesh)
   - [optimize_mesh](#optimize_mesh)
   - [validate_mesh](#validate_mesh)
6. [External Dependencies](#external-dependencies)
   - [text_to_image — Stable Diffusion](#text_to_image--stable-diffusion)
   - [optimize_mesh — PyMeshLab](#optimize_mesh--pymeshlab)
   - [validate_mesh — Slicer-based checks](#validate_mesh--slicer-based-checks)
7. [Project Structure](#project-structure)
8. [Development & Tests](#development--tests)

---

## Quick Start

```bash
# 1. Install core dependencies
pip install -r requirements.txt

# 2. Start the MCP server (stdio transport — suitable for MCP clients)
python -m mcp_server.server

# 3. Or test the pipeline directly from Python
python - <<'EOF'
from mcp_server.tools import text_to_image, image_to_mesh, optimize_mesh, validate_mesh

text_to_image.run("a bold letter A", output_path="/tmp/img.png", backend="basic")
image_to_mesh.run("/tmp/img.png",  output_path="/tmp/mesh.stl",      downsample=4)
optimize_mesh.run("/tmp/mesh.stl", output_path="/tmp/opt.stl",       repair=True)
result = validate_mesh.run("/tmp/opt.stl")
print("Printable:", result["is_printable"])
print("Issues:",    result["issues"])
EOF
```

---

## Pipeline Overview

| Step | Tool | Input | Output | Always available? |
|------|------|-------|--------|------------------|
| 1 | `text_to_image` | text prompt | PNG image | ✅ (`basic` backend) / ⚠️ (`stable_diffusion` backend needs GPU) / ⚠️ (`ollama` backend needs local Ollama) |
| 2 | `image_to_mesh` | PNG image | STL mesh | ✅ |
| 3 | `optimize_mesh` | STL mesh | repaired + simplified STL | ✅ |
| 4 | `validate_mesh` | STL mesh | printability report (dict) | ✅ |

---

## Installation

**Python 3.10 or later** is required.

```bash
# Clone the repository
git clone https://github.com/TomRome2Rio/ProjectForge.git
cd ProjectForge

# Install core dependencies
pip install -r requirements.txt

# Or install as an editable package (recommended for development)
pip install -e .
```

---

## Running the Server

### stdio transport (default — for MCP clients such as Claude Desktop)

```bash
python -m mcp_server.server
```

Add the server to your MCP client configuration.  For **Claude Desktop**, edit
`~/Library/Application Support/Claude/claude_desktop_config.json` (macOS) or
the equivalent path on your platform:

```json
{
  "mcpServers": {
    "projectforge": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/path/to/ProjectForge"
    }
  }
}
```

### Streamable-HTTP transport

```bash
python -m mcp_server.server --transport streamable-http --port 8080
```

### SSE transport

```bash
python -m mcp_server.server --transport sse --port 8080
```

---

## Tool Reference

### `text_to_image`

Converts a text prompt to a 2-D PNG image.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prompt` | `str` | — | Textual description of the image to generate |
| `output_path` | `str` | `"output.png"` | Destination path for the PNG |
| `backend` | `str` | `"stable_diffusion"` | `"stable_diffusion"`, `"basic"`, or `"ollama"` |
| `width` | `int` | `512` | Output width in pixels |
| `height` | `int` | `512` | Output height in pixels |

**Returns** a dict: `{ status, output_path, backend_used }`.

> ⚠️ The `stable_diffusion` backend requires additional software — see
> [External Dependencies](#text_to_image--stable-diffusion).
> Use `backend="basic"` to test the rest of the pipeline without a GPU.
> Use `backend="ollama"` for a no-GPU local option — see
> [External Dependencies](#text_to_image--ollama).

---

### `image_to_mesh`

Converts a 2-D image to a **watertight 3-D STL mesh** using a heightmap
extrusion technique: each pixel's brightness becomes the Z-height of the
corresponding vertex on the top surface.  A solid base and four side walls are
stitched on to form a closed solid.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `image_path` | `str` | — | Path to the input image (PNG, JPG, etc.) |
| `output_path` | `str` | `"mesh.stl"` | Destination path for the STL |
| `height_scale` | `float` | `10.0` | Maximum Z-height of the relief (model units) |
| `base_height` | `float` | `2.0` | Flat base thickness beneath the relief |
| `downsample` | `int` | `4` | Divide image dimensions by this factor before meshing |

**Returns** a dict: `{ status, output_path, vertices, faces, is_watertight }`.

> 💡 Increasing `downsample` reduces the face count dramatically.  A 512×512
> image with `downsample=1` produces ~500 k faces; `downsample=4` gives ~32 k.

---

### `optimize_mesh`

Repairs and optionally simplifies a 3-D mesh to prepare it for slicing and
printing.  Uses `trimesh` for all operations.

Repair passes (when `repair=True`):
1. Merge duplicate/near-duplicate vertices
2. Remove degenerate (zero-area) faces
3. Fix inconsistent face winding
4. Fix normals to point outward
5. Fill small holes

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `input_path` | `str` | — | Input mesh path (STL, OBJ, PLY, …) |
| `output_path` | `str` | `"optimized.stl"` | Destination path |
| `target_faces` | `int \| null` | `null` | Simplify to ~this many faces (`null` = skip) |
| `repair` | `bool` | `true` | Run all repair passes |

**Returns** a dict: `{ status, output_path, operations_applied, before, after }`.

> ⚠️ Advanced remeshing (isotropic remesh, thickness analysis) requires
> **PyMeshLab** — see [External Dependencies](#optimize_mesh--pymeshlab).

---

### `validate_mesh`

Checks whether a mesh satisfies the criteria required for successful 3-D
printing.

Critical checks (failures set `is_printable = false`):
- **Watertight** — no open boundary edges or holes
- **Consistent winding** — all normals point outward
- **Positive volume** — mesh is not inside-out
- **No degenerate faces** — no zero-area triangles
- **Volume ≥ min_volume** (if specified)

Informational warnings (do not affect `is_printable`):
- Multiple disconnected bodies
- Any dimension < 1 unit (possible scale issue)
- Advisory note about slicer-based checks

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `stl_path` | `str` | — | Path to the mesh to validate |
| `min_volume` | `float` | `0.0` | Minimum acceptable volume (`0` = no check) |

**Returns** a dict: `{ is_printable, checks, geometry, issues, warnings }`.

> ⚠️ Wall-thickness, overhang-angle, and support analysis require a slicer —
> see [External Dependencies](#validate_mesh--slicer-based-checks).

---

## External Dependencies

### `text_to_image` — Stable Diffusion

The `stable_diffusion` backend uses the
[`diffusers`](https://github.com/huggingface/diffusers) library from Hugging
Face to run Stable Diffusion **entirely on your local machine**.

**What you need to install:**

```bash
pip install diffusers transformers accelerate torch
```

**Hardware requirements:**
- A CUDA-capable GPU with at least **6 GB VRAM** is strongly recommended.
- CPU inference is supported but is very slow (minutes per image).

**Model download:**

The first run will download the default model
(`runwayml/stable-diffusion-v1-5`, ~4 GB) from Hugging Face Hub.  Set the
environment variable `SD_MODEL_ID` to use a different checkpoint:

```bash
export SD_MODEL_ID=stabilityai/stable-diffusion-2-1
python -m mcp_server.server
```

You can also pre-download the model:

```python
from diffusers import StableDiffusionPipeline
StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5")
```

**Alternative local backends (not yet wired in — future work):**

| Tool | Notes |
|------|-------|
| [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) | C++ implementation, lighter weight, no Python wrapper required |
| [ComfyUI](https://github.com/comfyanonymous/ComfyUI) | Full local diffusion UI; expose its REST API as a backend |

---

### `text_to_image` — Ollama

The `ollama` backend uses a **locally-running [Ollama](https://ollama.com) instance** to
interpret the prompt as a set of geometric shapes (circles, ellipses, rectangles) and
renders them as a **grayscale heightmap PNG**:

- Bright pixels → high relief in the final 3-D mesh.
- No GPU is required — any LLM model can be used.
- The backend falls back to the `basic` renderer when the model returns no parseable shapes.

**Setup:**

```bash
# 1. Install Ollama from https://ollama.com/download (macOS/Linux/Windows)

# 2. Start the server (runs in the background by default)
ollama serve

# 3. Pull a model — any instruct-tuned model works well
ollama pull llama3.2
```

**Use it:**

```python
from mcp_server.tools.text_to_image import run

result = run("a pyramid on a flat base", output_path="/tmp/img.png", backend="ollama")
print(result["backend_used"])
# → "ollama (model=llama3.2, shapes=3)"
```

**Environment variables:**

| Variable | Default | Purpose |
|----------|---------|---------|
| `OLLAMA_HOST` | `http://localhost:11434` | Base URL of the Ollama server |
| `OLLAMA_MODEL` | `llama3.2` | Model used for geometry description |

```bash
# Use a different model or a remote server
export OLLAMA_MODEL=mistral
export OLLAMA_HOST=http://192.168.1.100:11434
python -m mcp_server.server
```

---

### `optimize_mesh` — PyMeshLab

[PyMeshLab](https://pymeshlab.readthedocs.io/) wraps the full
[MeshLab](https://www.meshlab.net/) filter set and enables operations not
available in `trimesh`:

- Isotropic remeshing
- Minimum wall-thickness analysis
- Advanced hole-filling strategies
- UV unwrapping

**To install:**

```bash
pip install pymeshlab
```

PyMeshLab bundles its own MeshLab core — no separate MeshLab installation is
required.

**Placeholder:** The current `optimize_mesh` tool does not yet call PyMeshLab.
To add it, import `pymeshlab` inside `mcp_server/tools/optimize_mesh.py` and
call `pymeshlab.MeshSet()` after the trimesh repair pass.

---

### `validate_mesh` — Slicer-based checks

The following printability checks are **not** implemented by the current tool
and require a dedicated slicer application:

| Check | Recommended tool |
|-------|-----------------|
| **Minimum wall thickness** | [PrusaSlicer](https://www.prusa3d.com/page/prusaslicer_424/) → Analysis → Check printability; or [Meshmixer](https://meshmixer.com/) → Analysis → Thickness |
| **Overhang angle** | Any slicer (PrusaSlicer, [Ultimaker Cura](https://ultimaker.com/software/ultimaker-cura/), etc.) |
| **Support volume estimate** | Any slicer |
| **Layer-count preview** | Any slicer |

**PrusaSlicer CLI example** (pipe via subprocess):

```bash
prusa-slicer --info your_model.stl
```

**To wire this into the `validate_mesh` tool**, call
`subprocess.run(["prusa-slicer", "--info", stl_path], capture_output=True)`
inside `mcp_server/tools/validate_mesh.py` and parse its output.

---

## Project Structure

```
ProjectForge/
├── mcp_server/
│   ├── __init__.py
│   ├── server.py               # FastMCP server — registers all four tools
│   └── tools/
│       ├── __init__.py
│       ├── text_to_image.py    # Step 1: text → PNG
│       ├── image_to_mesh.py    # Step 2: PNG → STL (heightmap extrusion)
│       ├── optimize_mesh.py    # Step 3: repair + simplify STL
│       └── validate_mesh.py    # Step 4: printability checks
├── tests/
│   └── test_pipeline.py        # Smoke tests for all four tools + full pipeline
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## Development & Tests

```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Run the test suite
pytest tests/ -v
```

Tests cover:
- `text_to_image` — basic backend image creation and size; SD import-error path
- `image_to_mesh` — watertight assertion, downsample, height scale
- `optimize_mesh` — repair passes, simplification, passthrough
- `validate_mesh` — printable detection, volume threshold, geometry fields
- Full pipeline — end-to-end from basic text → validated STL
