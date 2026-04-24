"""
text_to_image tool — convert a text prompt to a 2D PNG image.

Three backends are supported:

1. **stable_diffusion** (default)
   Uses the `diffusers` library to run Stable Diffusion locally.
   ⚠️  EXTERNAL DEPENDENCY — see README §"External Dependencies" for setup.

2. **basic**
   Renders the prompt as styled text onto a gradient canvas using Pillow.
   No additional installation required; useful for quick smoke-tests.

3. **ollama**
   Calls a locally-running Ollama server to decompose the prompt into
   geometric primitives (circle, ellipse, rectangle) and renders them as
   a grayscale heightmap PNG (brighter = higher relief).
   Requires: ``ollama serve`` + at least one model pulled (e.g. llama3.2).
   Configure via ``OLLAMA_HOST`` and ``OLLAMA_MODEL`` env vars.
   Falls back to the ``basic`` renderer when the LLM returns no shapes.
"""

from __future__ import annotations

import os
from pathlib import Path


def run(
    prompt: str,
    output_path: str = "output.png",
    backend: str = "stable_diffusion",
    width: int = 512,
    height: int = 512,
) -> dict:
    """Convert a text prompt to a 2D PNG image.

    Args:
        prompt: The textual description of the image to generate.
        output_path: File path where the generated PNG will be saved.
        backend: One of:
                 ``"stable_diffusion"`` (requires diffusers + torch),
                 ``"basic"`` (Pillow only, always available), or
                 ``"ollama"`` (requires a running Ollama server).
        width: Output image width in pixels (used by the basic/ollama backends and
               passed as a hint to Stable Diffusion).
        height: Output image height in pixels.

    Returns:
        A dict with keys ``"status"``, ``"output_path"``, and ``"backend_used"``.
    """
    output_path = str(Path(output_path).resolve())
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    if backend == "stable_diffusion":
        return _run_stable_diffusion(prompt, output_path, width, height)
    if backend == "basic":
        return _run_basic(prompt, output_path, width, height)
    if backend == "ollama":
        return _run_ollama(prompt, output_path, width, height)

    raise ValueError(
        f"Unknown backend '{backend}'. "
        "Choose 'stable_diffusion', 'basic', or 'ollama'."
    )


# ---------------------------------------------------------------------------
# Backend: Stable Diffusion (requires diffusers + torch)
# ---------------------------------------------------------------------------

def _run_stable_diffusion(prompt: str, output_path: str, width: int, height: int) -> dict:
    """
    Generate an image with Stable Diffusion running **locally**.

    ⚠️  PLACEHOLDER — this backend requires external software that is NOT
    installed automatically.  See README §"External Dependencies: text_to_image"
    for full setup instructions.

    Minimum requirements:
      - ``pip install diffusers transformers accelerate torch``
      - A downloaded Stable Diffusion checkpoint (≈4 GB).
      - A CUDA-capable GPU is strongly recommended (CPU inference is very slow).

    The model used by default is ``runwayml/stable-diffusion-v1-5`` from
    Hugging Face Hub.  Set the environment variable ``SD_MODEL_ID`` to
    override it (e.g. ``SD_MODEL_ID=stabilityai/stable-diffusion-2-1``).
    """
    try:
        import torch
        from diffusers import StableDiffusionPipeline  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "The 'stable_diffusion' backend requires the 'diffusers' and 'torch' "
            "packages.  Install them with:\n\n"
            "    pip install diffusers transformers accelerate torch\n\n"
            "See README §'External Dependencies: text_to_image' for full details.\n"
            f"Original error: {exc}"
        ) from exc

    model_id = os.environ.get("SD_MODEL_ID", "runwayml/stable-diffusion-v1-5")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipe = pipe.to(device)

    image = pipe(
        prompt,
        width=width,
        height=height,
    ).images[0]
    image.save(output_path)

    return {
        "status": "success",
        "output_path": output_path,
        "backend_used": f"stable_diffusion ({model_id}, device={device})",
    }


# ---------------------------------------------------------------------------
# Backend: Basic Pillow rendering (always available)
# ---------------------------------------------------------------------------

def _run_basic(prompt: str, output_path: str, width: int, height: int) -> dict:
    """Render the prompt as styled text on a gradient canvas using Pillow."""
    from PIL import Image, ImageDraw, ImageFont  # type: ignore[import]

    # Build a simple vertical gradient background
    image = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(image)

    for y in range(height):
        ratio = y / height
        r = int(30 + 80 * ratio)
        g = int(60 + 100 * ratio)
        b = int(120 + 80 * ratio)
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    # Draw wrapped prompt text
    font = _load_font(size=max(14, width // 30))
    _draw_wrapped_text(draw, prompt, font, width, height)

    image.save(output_path)
    return {
        "status": "success",
        "output_path": output_path,
        "backend_used": "basic (Pillow)",
    }


def _load_font(size: int):
    from PIL import ImageFont  # type: ignore[import]

    for candidate in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]:
        if os.path.exists(candidate):
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def _draw_wrapped_text(draw, text: str, font, img_width: int, img_height: int) -> None:
    from PIL import ImageFont  # type: ignore[import]

    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        test = f"{current} {word}".strip()
        bbox = font.getbbox(test)
        if bbox[2] - bbox[0] <= img_width - 20:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)

    line_height = font.getbbox("A")[3] + 6
    total_height = line_height * len(lines)
    start_y = max(10, (img_height - total_height) // 2)

    for i, line in enumerate(lines):
        bbox = font.getbbox(line)
        x = (img_width - (bbox[2] - bbox[0])) // 2
        y = start_y + i * line_height
        # Shadow
        draw.text((x + 2, y + 2), line, font=font, fill=(0, 0, 0))
        draw.text((x, y), line, font=font, fill=(255, 255, 255))


# ---------------------------------------------------------------------------
# Backend: Ollama (locally-hosted LLM → geometric heightmap)
# ---------------------------------------------------------------------------

def _run_ollama(prompt: str, output_path: str, width: int, height: int) -> dict:
    """Ask a local Ollama LLM to describe the object as geometric shapes, then
    render those shapes as a grayscale heightmap PNG (brightness = Z height).

    The Ollama server must be running (``ollama serve``) and at least one model
    must be available (``ollama pull llama3.2``).

    Environment variables:
        OLLAMA_HOST  — base URL of the Ollama server
                       (default: ``http://localhost:11434``)
        OLLAMA_MODEL — model name to use for geometry description
                       (default: ``llama3.2``)

    Falls back to the ``basic`` renderer when the LLM returns no parseable shapes.

    Raises:
        ConnectionError: When the Ollama server is not reachable.
    """
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    model = os.environ.get("OLLAMA_MODEL", "llama3.2")

    shapes = _query_ollama_geometry(prompt, host, model)
    return _render_geometry_heightmap(shapes, prompt, output_path, width, height, model)


def _query_ollama_geometry(prompt: str, host: str, model: str) -> list[dict]:
    """Call the Ollama ``/api/generate`` endpoint and parse the JSON shape list.

    Returns a (possibly empty) list of shape dicts.
    Raises ``ConnectionError`` when the server cannot be reached.
    """
    import json
    import urllib.error
    import urllib.request

    system_prompt = (
        "You are a 3D printing design assistant. "
        "Convert the user's object description into JSON geometry for a 2D heightmap. "
        "Output ONLY valid JSON matching this schema (no markdown, no explanation):\n"
        '{"shapes": [{"type": "circle", "cx": 0.5, "cy": 0.5, "r": 0.3, "height": 0.9}]}\n'
        "Supported shape types:\n"
        "  circle     — cx, cy (centre, 0-1), r (radius, 0-1), height (0-1)\n"
        "  ellipse    — cx, cy (centre, 0-1), rx, ry (radii, 0-1), height (0-1)\n"
        "  rectangle  — x, y (top-left, 0-1), w, h (size, 0-1), height (0-1)\n"
        "height=1.0 means maximum relief height; height=0.0 means flat/background."
    )

    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "system": system_prompt,
        "stream": False,
        "format": "json",
    }).encode()

    req = urllib.request.Request(
        f"{host}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
    except (urllib.error.URLError, OSError) as exc:
        raise ConnectionError(
            f"Ollama is not running or unreachable at '{host}'.\n"
            "  Start the server :  ollama serve\n"
            "  Pull a model     :  ollama pull llama3.2\n"
            "  Custom URL       :  export OLLAMA_HOST=http://<host>:<port>\n"
            f"Original error: {exc}"
        ) from exc

    raw_response = data.get("response", "{}")
    try:
        geometry = json.loads(raw_response)
        shapes = geometry.get("shapes", [])
        if not isinstance(shapes, list):
            shapes = []
    except (json.JSONDecodeError, AttributeError):
        shapes = []

    return shapes


def _render_geometry_heightmap(
    shapes: list[dict],
    prompt: str,
    output_path: str,
    width: int,
    height: int,
    model: str,
) -> dict:
    """Render a list of shape descriptors as a grayscale heightmap PNG.

    Each shape's ``height`` value (0–1) maps directly to pixel brightness
    (0 = black = lowest relief; 255 = white = highest relief).

    Falls back to ``_run_basic`` when *shapes* is empty.
    """
    from PIL import Image, ImageDraw  # type: ignore[import]

    if not shapes:
        result = _run_basic(prompt, output_path, width, height)
        result["backend_used"] = f"ollama->basic (model={model}, no valid shapes returned)"
        return result

    img = Image.new("L", (width, height), 0)  # black background (lowest)
    draw = ImageDraw.Draw(img)

    for shape in shapes:
        if not isinstance(shape, dict):
            continue

        shape_type = str(shape.get("type", "")).lower()
        try:
            gray = max(0, min(255, int(float(shape.get("height", 0.5)) * 255)))
        except (TypeError, ValueError):
            gray = 128

        try:
            if shape_type in ("circle", "ellipse"):
                cx = int(float(shape.get("cx", 0.5)) * width)
                cy = int(float(shape.get("cy", 0.5)) * height)
                if shape_type == "circle":
                    r = float(shape.get("r", 0.2))
                    rx = int(r * width)
                    ry = int(r * height)
                else:
                    rx = int(float(shape.get("rx", 0.2)) * width)
                    ry = int(float(shape.get("ry", 0.2)) * height)
                draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=gray)

            elif shape_type == "rectangle":
                x = int(float(shape.get("x", 0.1)) * width)
                y = int(float(shape.get("y", 0.1)) * height)
                w = int(float(shape.get("w", 0.8)) * width)
                h_px = int(float(shape.get("h", 0.8)) * height)
                draw.rectangle([x, y, x + w, y + h_px], fill=gray)

        except (TypeError, ValueError):
            continue

    img.save(output_path)
    return {
        "status": "success",
        "output_path": output_path,
        "backend_used": f"ollama (model={model}, shapes={len(shapes)})",
    }
