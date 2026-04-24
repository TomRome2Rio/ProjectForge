"""
text_to_image tool — convert a text prompt to a 2D PNG image.

Two backends are supported:

1. **stable_diffusion** (default)
   Uses the `diffusers` library to run Stable Diffusion locally.
   ⚠️  EXTERNAL DEPENDENCY — see README §"External Dependencies" for setup.

2. **basic**
   Renders the prompt as styled text onto a gradient canvas using Pillow.
   No additional installation required; useful for quick smoke-tests.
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
        backend: ``"stable_diffusion"`` (requires diffusers + torch) or
                 ``"basic"`` (Pillow only, always available).
        width: Output image width in pixels (used by the basic backend and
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

    raise ValueError(f"Unknown backend '{backend}'. Choose 'stable_diffusion' or 'basic'.")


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
