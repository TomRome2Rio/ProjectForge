"""
ProjectForge MCP Server
=======================

A Model Context Protocol server exposing a four-step 2D-to-3D pipeline:

  1. text_to_image  — generate a 2-D PNG from a text prompt
  2. image_to_mesh  — convert a PNG to a printable 3-D STL via heightmap
  3. optimize_mesh  — repair and simplify a mesh for FDM/SLA printing
  4. validate_mesh  — verify that a mesh satisfies printability checks

Usage
-----
Run the server with the stdio transport (suitable for direct MCP client use):

    python -m mcp_server.server

Or with a streamable-HTTP transport on a custom port:

    python -m mcp_server.server --transport streamable-http --port 8080

See README.md for full setup and configuration details.
"""

from __future__ import annotations

from typing import Annotated

from mcp.server.fastmcp import FastMCP

from mcp_server.tools import text_to_image as _text_to_image_mod
from mcp_server.tools import image_to_mesh as _image_to_mesh_mod
from mcp_server.tools import optimize_mesh as _optimize_mesh_mod
from mcp_server.tools import validate_mesh as _validate_mesh_mod

# ---------------------------------------------------------------------------
# Server definition
# ---------------------------------------------------------------------------

mcp = FastMCP(
    name="ProjectForge 3D Pipeline",
    instructions=(
        "A pipeline server that converts a text prompt all the way through "
        "to a validated, print-ready 3-D STL mesh.\n\n"
        "Typical workflow:\n"
        "  1. Call text_to_image with a prompt to create a source image.\n"
        "  2. Call image_to_mesh on the resulting PNG to produce an STL.\n"
        "  3. Call optimize_mesh to repair and simplify the STL.\n"
        "  4. Call validate_mesh to confirm the mesh is printable."
    ),
)


# ---------------------------------------------------------------------------
# Tool: text_to_image
# ---------------------------------------------------------------------------

@mcp.tool()
def text_to_image(
    prompt: Annotated[str, "Textual description of the image to generate"],
    output_path: Annotated[str, "Destination path for the PNG file"] = "output.png",
    backend: Annotated[
        str,
        "Image generation backend: 'stable_diffusion' (requires diffusers + torch, "
        "see README), 'basic' (Pillow only, always available), or "
        "'ollama' (requires a running Ollama server, see README)",
    ] = "stable_diffusion",
    width: Annotated[int, "Output image width in pixels"] = 512,
    height: Annotated[int, "Output image height in pixels"] = 512,
) -> dict:
    """Convert a text prompt to a 2-D PNG image.

    Use ``backend='basic'`` for a quick test without a GPU; use
    ``backend='stable_diffusion'`` for high-quality AI-generated images
    (requires diffusers + torch — see README §'External Dependencies'); use
    ``backend='ollama'`` for a locally-hosted LLM that renders geometric
    heightmaps without a GPU (requires ``ollama serve`` — see README).
    """
    return _text_to_image_mod.run(
        prompt=prompt,
        output_path=output_path,
        backend=backend,
        width=width,
        height=height,
    )


# ---------------------------------------------------------------------------
# Tool: image_to_mesh
# ---------------------------------------------------------------------------

@mcp.tool()
def image_to_mesh(
    image_path: Annotated[str, "Path to the input image (PNG, JPG, etc.)"],
    output_path: Annotated[str, "Destination path for the STL file"] = "mesh.stl",
    height_scale: Annotated[
        float, "Maximum relief height in model units (brighter = higher)"
    ] = 10.0,
    base_height: Annotated[
        float,
        "Flat-base thickness below the relief (ensures minimum wall thickness)",
    ] = 2.0,
    downsample: Annotated[
        int,
        "Divide image dimensions by this factor before meshing "
        "(larger = fewer faces, faster). Use 1 for full resolution.",
    ] = 4,
) -> dict:
    """Convert a 2-D image to a watertight 3-D STL mesh via heightmap extrusion.

    Bright pixels become high points; dark pixels become low points.  A solid
    base is added so the result can be sliced and printed without further
    repair.
    """
    return _image_to_mesh_mod.run(
        image_path=image_path,
        output_path=output_path,
        height_scale=height_scale,
        base_height=base_height,
        downsample=downsample,
    )


# ---------------------------------------------------------------------------
# Tool: optimize_mesh
# ---------------------------------------------------------------------------

@mcp.tool()
def optimize_mesh(
    input_path: Annotated[str, "Path to the mesh to optimise (STL, OBJ, PLY, etc.)"],
    output_path: Annotated[str, "Destination path for the optimised mesh"] = "optimized.stl",
    target_faces: Annotated[
        int | None,
        "Simplify the mesh to approximately this many faces.  "
        "Pass null/None to skip simplification.",
    ] = None,
    repair: Annotated[
        bool,
        "Run repair passes: merge vertices, remove degenerates, fix winding/normals, fill holes",
    ] = True,
) -> dict:
    """Repair and simplify a 3-D mesh to make it suitable for printing.

    Applies trimesh repair passes and optional quadric-error mesh
    simplification.  For advanced remeshing (e.g. isotropic remesh,
    thickness analysis) install PyMeshLab — see README §'External
    Dependencies'.
    """
    return _optimize_mesh_mod.run(
        input_path=input_path,
        output_path=output_path,
        target_faces=target_faces,
        repair=repair,
    )


# ---------------------------------------------------------------------------
# Tool: validate_mesh
# ---------------------------------------------------------------------------

@mcp.tool()
def validate_mesh(
    stl_path: Annotated[str, "Path to the mesh file to validate (STL, OBJ, PLY, etc.)"],
    min_volume: Annotated[
        float,
        "Minimum acceptable volume in model units³ (0 = no minimum)",
    ] = 0.0,
) -> dict:
    """Validate a 3-D mesh for printability.

    Returns a full report including watertight status, winding consistency,
    volume, bounding-box dimensions, degenerate face count, and a top-level
    ``is_printable`` boolean.

    Note: wall-thickness and overhang analysis require a slicer tool — see
    README §'External Dependencies: validate_mesh'.
    """
    return _validate_mesh_mod.run(stl_path=stl_path, min_volume=min_volume)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ProjectForge MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default="stdio",
        help="MCP transport to use (default: stdio)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind to when using HTTP transports (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to listen on when using HTTP transports (default: 8000)",
    )
    args = parser.parse_args()

    mcp.settings.host = args.host
    mcp.settings.port = args.port
    mcp.run(transport=args.transport)
