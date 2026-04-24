"""
validate_mesh tool — check whether a 3D mesh is ready for printing.

Checks performed entirely with ``trimesh`` (no external tools required):
  ✅  Watertight / closed shell (no open edges or holes)
  ✅  Manifold geometry (every edge shared by exactly 1 or 2 faces)
  ✅  Consistent outward-facing normals
  ✅  Positive volume (mesh is not inside-out)
  ✅  No degenerate (zero-area) faces
  ✅  Bounding-box and vertex/face counts

Checks that require additional tooling (noted as "not checked"):
  ⚠️  Minimum wall thickness  → needs Slic3r/PrusaSlicer or
                                  Meshmixer's thickness analysis
  ⚠️  Overhang angle analysis  → needs a slicer (PrusaSlicer, Cura, etc.)
  ⚠️  Support material estimate → needs a slicer

See README §"External Dependencies: validate_mesh" for instructions on
installing and using slicer-based checks.
"""

from __future__ import annotations

from pathlib import Path


def run(stl_path: str, min_volume: float = 0.0) -> dict:
    """Validate a 3D mesh for printability.

    Args:
        stl_path: Path to the mesh file to validate (STL, OBJ, PLY, etc.).
        min_volume: Minimum acceptable volume (in model units³).  Set to
                    ``0.0`` to skip the volume threshold check.

    Returns:
        A dict containing individual check results, summary counts, a boolean
        ``"is_printable"`` (True only when all critical checks pass), and
        human-readable ``"issues"`` and ``"warnings"`` lists.
    """
    import trimesh  # type: ignore[import]
    import numpy as np

    mesh = trimesh.load(str(Path(stl_path).resolve()), force="mesh")

    issues: list[str] = []
    warnings: list[str] = []

    # ------------------------------------------------------------------
    # Critical checks
    # ------------------------------------------------------------------

    is_watertight = bool(mesh.is_watertight)
    if not is_watertight:
        issues.append(
            "Mesh is NOT watertight — it has open holes or boundary edges. "
            "Most slicers will refuse to print this or produce incorrect results."
        )

    is_winding_consistent = bool(mesh.is_winding_consistent)
    if not is_winding_consistent:
        issues.append(
            "Face winding is inconsistent — some normals point inward. "
            "Run optimize_mesh with repair=True to fix this."
        )

    volume = float(mesh.volume) if is_watertight else 0.0
    has_positive_volume = volume > 0
    if is_watertight and not has_positive_volume:
        issues.append(
            "Volume is zero or negative — the mesh may be inside-out. "
            "Run optimize_mesh to repair winding."
        )

    if min_volume > 0 and volume < min_volume:
        issues.append(
            f"Volume ({volume:.4f}) is below the required minimum ({min_volume}). "
            "The model may be too small to print correctly."
        )

    # Degenerate faces
    degenerate_count = int(np.sum(~mesh.nondegenerate_faces()))
    if degenerate_count > 0:
        issues.append(
            f"{degenerate_count} degenerate (zero-area) face(s) found. "
            "Run optimize_mesh with repair=True to remove them."
        )

    # ------------------------------------------------------------------
    # Informational warnings
    # ------------------------------------------------------------------

    body_count = len(mesh.split(only_watertight=False))
    if body_count > 1:
        warnings.append(
            f"Mesh contains {body_count} disconnected bodies. "
            "Verify this is intentional; some slicers handle multi-body meshes differently."
        )

    bounds = mesh.bounds  # shape (2, 3): [[min_x, min_y, min_z], [max_x, max_y, max_z]]
    dims = bounds[1] - bounds[0]
    if any(d < 1.0 for d in dims):
        warnings.append(
            f"At least one dimension is less than 1 unit ({dims}). "
            "If units are millimetres, the model may be too thin to print."
        )

    warnings.append(
        "Wall-thickness, overhang, and support analysis require a slicer "
        "(e.g. PrusaSlicer, Cura) — see README §'External Dependencies: validate_mesh'."
    )

    is_printable = len(issues) == 0

    return {
        "is_printable": is_printable,
        "checks": {
            "is_watertight": is_watertight,
            "is_winding_consistent": is_winding_consistent,
            "has_positive_volume": has_positive_volume,
            "degenerate_faces": degenerate_count,
            "body_count": body_count,
        },
        "geometry": {
            "vertices": len(mesh.vertices),
            "faces": len(mesh.faces),
            "volume": volume,
            "bounds_min": bounds[0].tolist(),
            "bounds_max": bounds[1].tolist(),
            "dimensions": dims.tolist(),
        },
        "issues": issues,
        "warnings": warnings,
    }
