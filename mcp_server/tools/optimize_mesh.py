"""
optimize_mesh tool — repair and simplify a 3D mesh for FDM/SLA printing.

Optimisation steps (all performed by ``trimesh``):
  1. Merge duplicate vertices.
  2. Remove degenerate (zero-area) faces.
  3. Fix inconsistent face winding (so normals point outward).
  4. Fill small holes.
  5. (Optional) Quadric-error mesh simplification to a target face count.

For more advanced optimisation (e.g. auto-support generation, overhang
analysis, or aggressive remeshing) consider installing MeshLab/PyMeshLab —
see README §"External Dependencies: optimize_mesh".
"""

from __future__ import annotations

from pathlib import Path


def run(
    input_path: str,
    output_path: str = "optimized.stl",
    target_faces: int | None = None,
    repair: bool = True,
) -> dict:
    """Repair and optionally simplify a mesh for 3D printing.

    Args:
        input_path: Path to the input mesh file (STL, OBJ, PLY, etc.).
        output_path: Destination path for the optimised mesh.
        target_faces: If given, simplify the mesh to approximately this many
                      faces using quadric error decimation.  ``None`` skips
                      simplification.
        repair: When ``True`` (default) run all repair passes before export:
                merge vertices, remove degenerate faces, fix winding, fill
                holes.

    Returns:
        A dict describing the optimised mesh and which operations were applied.
    """
    import trimesh  # type: ignore[import]
    import trimesh.repair as tr  # type: ignore[import]

    output_path = str(Path(output_path).resolve())

    mesh = trimesh.load(str(Path(input_path).resolve()), force="mesh")

    stats_before = {
        "vertices": len(mesh.vertices),
        "faces": len(mesh.faces),
        "is_watertight": bool(mesh.is_watertight),
    }

    operations: list[str] = []

    if repair:
        # Merge duplicate / close vertices
        mesh.merge_vertices()
        operations.append("merge_vertices")

        # Remove faces with zero area
        mask = mesh.nondegenerate_faces()
        mesh.update_faces(mask)
        operations.append("remove_degenerate_faces")

        # Make all face normals consistently outward-facing
        tr.fix_winding(mesh)
        operations.append("fix_winding")

        tr.fix_normals(mesh)
        operations.append("fix_normals")

        # Fill small holes
        tr.fill_holes(mesh)
        operations.append("fill_holes")

    if target_faces is not None and len(mesh.faces) > target_faces:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=target_faces)
            operations.append(f"simplify_quadric_decimation(target={target_faces})")
        except (ImportError, ModuleNotFoundError):
            operations.append(
                f"simplify_quadric_decimation SKIPPED — install fast-simplification: "
                "pip install fast-simplification"
            )

    mesh.export(output_path)

    return {
        "status": "success",
        "output_path": output_path,
        "operations_applied": operations,
        "before": stats_before,
        "after": {
            "vertices": len(mesh.vertices),
            "faces": len(mesh.faces),
            "is_watertight": bool(mesh.is_watertight),
        },
    }
