"""
image_to_mesh tool — convert a 2D image to a 3D solid STL mesh.

The image is converted to a grayscale heightmap; each pixel's brightness
becomes the Z-height of the corresponding point on the top surface.  A flat
bottom at Z = 0 and four side walls are stitched on so the result is a
**closed, watertight** solid — a shape suitable for slicing and printing.

No external dependencies are required beyond ``Pillow``, ``numpy``, and
``trimesh`` (all listed in ``requirements.txt``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def run(
    image_path: str,
    output_path: str = "mesh.stl",
    height_scale: float = 10.0,
    base_height: float = 2.0,
    downsample: int = 4,
) -> dict:
    """Convert a 2D image to a 3D STL mesh via heightmap extrusion.

    Args:
        image_path: Path to the input image (any format supported by Pillow).
        output_path: Destination path for the exported STL file.
        height_scale: Maximum Z-height of the relief in millimetres (or model
                      units).  Brighter pixels → higher relief.
        base_height: Thickness of the solid base beneath the relief.  Keeps
                     the bottom flat and ensures minimum wall thickness.
        downsample: Divide both image dimensions by this integer before
                    building the mesh.  Larger values → fewer faces (faster).
                    Use 1 for full resolution (may create very large meshes).

    Returns:
        A dict with keys ``"status"``, ``"output_path"``, ``"vertices"``,
        ``"faces"``, and ``"is_watertight"``.
    """
    from PIL import Image  # type: ignore[import]
    import trimesh  # type: ignore[import]

    output_path = str(Path(output_path).resolve())

    # ------------------------------------------------------------------
    # 1. Load image → normalised float heightmap  [0, 1]
    # ------------------------------------------------------------------
    img = Image.open(image_path).convert("L")

    if downsample > 1:
        new_w = max(2, img.width // downsample)
        new_h = max(2, img.height // downsample)
        img = img.resize((new_w, new_h), Image.LANCZOS)

    heights_norm = np.array(img, dtype=np.float64) / 255.0  # shape (rows, cols)

    # ------------------------------------------------------------------
    # 2. Build a watertight solid from the heightmap
    # ------------------------------------------------------------------
    mesh = _heightmap_to_solid(heights_norm, height_scale=height_scale, base_height=base_height)

    # ------------------------------------------------------------------
    # 3. Export
    # ------------------------------------------------------------------
    mesh.export(output_path)

    return {
        "status": "success",
        "output_path": output_path,
        "vertices": len(mesh.vertices),
        "faces": len(mesh.faces),
        "is_watertight": bool(mesh.is_watertight),
    }


# ---------------------------------------------------------------------------
# Heightmap → watertight solid
# ---------------------------------------------------------------------------

def _heightmap_to_solid(
    heights_norm: np.ndarray,
    height_scale: float,
    base_height: float,
) -> "trimesh.Trimesh":
    """
    Turn a 2-D normalised height array (values in [0, 1]) into a watertight
    trimesh solid.

    The solid has:
      - a **top surface** that follows the heightmap relief
      - a **flat bottom** at Z = 0
      - four **side walls** connecting top perimeter to bottom perimeter
    """
    import trimesh  # type: ignore[import]

    rows, cols = heights_norm.shape
    z_top = base_height + heights_norm * height_scale  # absolute Z of each top vertex

    n = rows * cols  # number of top/bottom vertices

    # ------------------------------------------------------------------
    # Vertex arrays (top and bottom share the same XY grid)
    # ------------------------------------------------------------------
    xs = np.arange(cols, dtype=np.float64)
    ys = np.arange(rows, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys)  # both shape (rows, cols)

    top_verts = np.column_stack([xx.ravel(), yy.ravel(), z_top.ravel()])
    bot_verts = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(n)])

    vertices = np.vstack([top_verts, bot_verts])  # shape (2n, 3)

    def top(i: int, j: int) -> int:
        return i * cols + j

    def bot(i: int, j: int) -> int:
        return n + i * cols + j

    faces: list[list[int]] = []

    # ------------------------------------------------------------------
    # Top surface — counter-clockwise when viewed from above (+Z)
    # ------------------------------------------------------------------
    for i in range(rows - 1):
        for j in range(cols - 1):
            t00, t01 = top(i, j), top(i, j + 1)
            t10, t11 = top(i + 1, j), top(i + 1, j + 1)
            faces.append([t00, t11, t01])
            faces.append([t00, t10, t11])

    # ------------------------------------------------------------------
    # Bottom surface — clockwise when viewed from above (normal points -Z)
    # ------------------------------------------------------------------
    for i in range(rows - 1):
        for j in range(cols - 1):
            b00, b01 = bot(i, j), bot(i, j + 1)
            b10, b11 = bot(i + 1, j), bot(i + 1, j + 1)
            faces.append([b00, b01, b11])
            faces.append([b00, b11, b10])

    # ------------------------------------------------------------------
    # Side walls (4 edges of the grid)
    # ------------------------------------------------------------------

    # Front edge  (i = 0, y = 0)  — normal points in -Y
    for j in range(cols - 1):
        t0, t1 = top(0, j), top(0, j + 1)
        b0, b1 = bot(0, j), bot(0, j + 1)
        faces.append([t0, b0, b1])
        faces.append([t0, b1, t1])

    # Back edge  (i = rows-1, y = rows-1)  — normal points in +Y
    for j in range(cols - 1):
        t0, t1 = top(rows - 1, j), top(rows - 1, j + 1)
        b0, b1 = bot(rows - 1, j), bot(rows - 1, j + 1)
        faces.append([t0, b1, b0])
        faces.append([t0, t1, b1])

    # Left edge  (j = 0, x = 0)  — normal points in -X
    for i in range(rows - 1):
        t0, t1 = top(i, 0), top(i + 1, 0)
        b0, b1 = bot(i, 0), bot(i + 1, 0)
        faces.append([t0, b1, b0])
        faces.append([t0, t1, b1])

    # Right edge  (j = cols-1, x = cols-1)  — normal points in +X
    for i in range(rows - 1):
        t0, t1 = top(i, cols - 1), top(i + 1, cols - 1)
        b0, b1 = bot(i, cols - 1), bot(i + 1, cols - 1)
        faces.append([t0, b0, b1])
        faces.append([t0, b1, t1])

    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=np.array(faces, dtype=np.int32),
        process=True,
    )
    return mesh
