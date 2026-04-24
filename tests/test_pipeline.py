"""
Smoke tests for the ProjectForge MCP tool implementations.

These tests exercise each tool module directly (not via MCP transport) using
only the always-available dependencies: Pillow, trimesh, numpy.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_test_image(path: str, width: int = 32, height: int = 32) -> None:
    """Create a small greyscale PNG for testing."""
    arr = np.random.randint(0, 256, (height, width), dtype=np.uint8)
    Image.fromarray(arr, mode="L").save(path)


# ---------------------------------------------------------------------------
# text_to_image — basic backend
# ---------------------------------------------------------------------------

class TestTextToImage:
    def test_basic_backend_creates_file(self, tmp_path):
        from mcp_server.tools.text_to_image import run

        out = str(tmp_path / "out.png")
        result = run(prompt="a red cube", output_path=out, backend="basic")

        assert result["status"] == "success"
        assert result["output_path"] == out
        assert "basic" in result["backend_used"].lower()
        assert Path(out).is_file()
        # Verify it is a valid image
        img = Image.open(out)
        assert img.size == (512, 512)

    def test_basic_backend_custom_size(self, tmp_path):
        from mcp_server.tools.text_to_image import run

        out = str(tmp_path / "out.png")
        result = run(prompt="test", output_path=out, backend="basic", width=128, height=64)

        assert result["status"] == "success"
        img = Image.open(out)
        assert img.size == (128, 64)

    def test_unknown_backend_raises(self, tmp_path):
        from mcp_server.tools.text_to_image import run

        with pytest.raises(ValueError, match="Unknown backend"):
            run(prompt="x", output_path=str(tmp_path / "x.png"), backend="invalid")

    def test_stable_diffusion_missing_raises_import_error(self, tmp_path, monkeypatch):
        """If diffusers is not installed, a clear ImportError should be raised."""
        import builtins
        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name in ("torch", "diffusers"):
                raise ImportError(f"Mock: {name} not available")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)

        from mcp_server.tools import text_to_image as tti_module
        with pytest.raises(ImportError, match="diffusers"):
            tti_module._run_stable_diffusion(
                "test", str(tmp_path / "x.png"), 512, 512
            )


# ---------------------------------------------------------------------------
# text_to_image — Ollama backend
# ---------------------------------------------------------------------------

class TestTextToImageOllama:
    """Tests for the ollama backend; Ollama API calls are mocked."""

    def _make_fake_urlopen(self, monkeypatch, response_body: bytes):
        """Patch urllib.request.urlopen to return *response_body* as the response."""
        import urllib.request

        class _FakeResponse:
            def read(self):
                return response_body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

        monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _FakeResponse())

    def test_ollama_unavailable_raises_connection_error(self, tmp_path, monkeypatch):
        """When Ollama is not running, a clear ConnectionError should be raised."""
        import urllib.error
        import urllib.request

        def _raise(*args, **kwargs):
            raise urllib.error.URLError("Connection refused")

        monkeypatch.setattr(urllib.request, "urlopen", _raise)

        from mcp_server.tools.text_to_image import run

        with pytest.raises(ConnectionError, match="[Oo]llama"):
            run(prompt="a red cube", output_path=str(tmp_path / "out.png"), backend="ollama")

    def test_ollama_invalid_json_falls_back_to_basic(self, tmp_path, monkeypatch):
        """When Ollama returns unparseable JSON, fall back to the basic renderer."""
        import json

        response_body = json.dumps({"response": "not valid json {{{"}).encode()
        self._make_fake_urlopen(monkeypatch, response_body)

        from mcp_server.tools.text_to_image import run

        out = str(tmp_path / "out.png")
        result = run(prompt="a sphere", output_path=out, backend="ollama")

        assert result["status"] == "success"
        assert "ollama" in result["backend_used"]
        assert result["backend_used"].startswith("ollama->basic")
        assert Path(out).is_file()

    def test_ollama_empty_shapes_falls_back_to_basic(self, tmp_path, monkeypatch):
        """When Ollama returns an empty shapes list, fall back to the basic renderer."""
        import json

        response_body = json.dumps({"response": json.dumps({"shapes": []})}).encode()
        self._make_fake_urlopen(monkeypatch, response_body)

        from mcp_server.tools.text_to_image import run

        out = str(tmp_path / "out.png")
        result = run(prompt="a cube", output_path=out, backend="ollama")

        assert result["status"] == "success"
        assert result["backend_used"].startswith("ollama->basic")
        assert Path(out).is_file()

    def test_ollama_circle_renders_grayscale_heightmap(self, tmp_path, monkeypatch):
        """A valid circle shape should produce a grayscale (mode=L) PNG."""
        import json

        shapes = [{"type": "circle", "cx": 0.5, "cy": 0.5, "r": 0.3, "height": 0.9}]
        response_body = json.dumps(
            {"response": json.dumps({"shapes": shapes})}
        ).encode()
        self._make_fake_urlopen(monkeypatch, response_body)

        from mcp_server.tools.text_to_image import run

        out = str(tmp_path / "out.png")
        result = run(prompt="a sphere", output_path=out, backend="ollama")

        assert result["status"] == "success"
        assert "ollama" in result["backend_used"]
        assert "shapes=1" in result["backend_used"]
        img = Image.open(out)
        assert img.mode == "L", "Ollama backend should produce a grayscale (L-mode) heightmap"
        assert img.size == (512, 512)

    def test_ollama_multiple_shapes_render(self, tmp_path, monkeypatch):
        """Multiple shapes (circle, ellipse, rectangle) should all render without error."""
        import json

        shapes = [
            {"type": "circle", "cx": 0.5, "cy": 0.5, "r": 0.3, "height": 0.9},
            {"type": "ellipse", "cx": 0.2, "cy": 0.8, "rx": 0.15, "ry": 0.1, "height": 0.5},
            {"type": "rectangle", "x": 0.1, "y": 0.1, "w": 0.8, "h": 0.2, "height": 0.3},
        ]
        response_body = json.dumps(
            {"response": json.dumps({"shapes": shapes})}
        ).encode()
        self._make_fake_urlopen(monkeypatch, response_body)

        from mcp_server.tools.text_to_image import run

        out = str(tmp_path / "out.png")
        result = run(
            prompt="a tower on a rectangular base",
            output_path=out,
            backend="ollama",
            width=256,
            height=256,
        )

        assert result["status"] == "success"
        assert "shapes=3" in result["backend_used"]
        img = Image.open(out)
        assert img.mode == "L"
        assert img.size == (256, 256)

    def test_ollama_unknown_backend_raises(self, tmp_path):
        """Passing an unrecognised backend name should raise ValueError."""
        from mcp_server.tools.text_to_image import run

        with pytest.raises(ValueError, match="Unknown backend"):
            run(prompt="x", output_path=str(tmp_path / "x.png"), backend="invalid")


# ---------------------------------------------------------------------------
# image_to_mesh
# ---------------------------------------------------------------------------

class TestImageToMesh:
    def test_produces_stl(self, tmp_path):
        from mcp_server.tools.image_to_mesh import run

        img_path = str(tmp_path / "test.png")
        stl_path = str(tmp_path / "mesh.stl")
        _make_test_image(img_path)

        result = run(image_path=img_path, output_path=stl_path, downsample=8)

        assert result["status"] == "success"
        assert result["output_path"] == stl_path
        assert Path(stl_path).is_file()
        assert result["vertices"] > 0
        assert result["faces"] > 0

    def test_mesh_is_watertight(self, tmp_path):
        """The heightmap solid must be watertight for printing."""
        from mcp_server.tools.image_to_mesh import run

        img_path = str(tmp_path / "test.png")
        stl_path = str(tmp_path / "mesh.stl")
        _make_test_image(img_path, width=16, height=16)

        result = run(image_path=img_path, output_path=stl_path, downsample=1)

        assert result["is_watertight"] is True, (
            "Heightmap mesh must be watertight; check side-wall winding in image_to_mesh.py"
        )

    def test_downsample_reduces_face_count(self, tmp_path):
        from mcp_server.tools.image_to_mesh import run

        img_path = str(tmp_path / "test.png")
        _make_test_image(img_path, width=64, height=64)

        result_fine = run(
            image_path=img_path,
            output_path=str(tmp_path / "fine.stl"),
            downsample=1,
        )
        result_coarse = run(
            image_path=img_path,
            output_path=str(tmp_path / "coarse.stl"),
            downsample=4,
        )

        assert result_coarse["faces"] < result_fine["faces"]

    def test_height_scale_affects_mesh(self, tmp_path):
        import trimesh

        from mcp_server.tools.image_to_mesh import run

        img_path = str(tmp_path / "test.png")
        _make_test_image(img_path, width=16, height=16)

        stl_low = str(tmp_path / "low.stl")
        stl_high = str(tmp_path / "high.stl")

        run(image_path=img_path, output_path=stl_low, height_scale=5.0, downsample=1)
        run(image_path=img_path, output_path=stl_high, height_scale=20.0, downsample=1)

        mesh_low = trimesh.load(stl_low, force="mesh")
        mesh_high = trimesh.load(stl_high, force="mesh")

        # Higher scale → taller bounding box
        z_low = mesh_low.bounds[1][2] - mesh_low.bounds[0][2]
        z_high = mesh_high.bounds[1][2] - mesh_high.bounds[0][2]
        assert z_high > z_low


# ---------------------------------------------------------------------------
# optimize_mesh
# ---------------------------------------------------------------------------

class TestOptimizeMesh:
    def _make_stl(self, tmp_path) -> str:
        """Create a small sphere STL using trimesh for testing."""
        import trimesh

        mesh = trimesh.creation.icosphere(subdivisions=2)
        path = str(tmp_path / "input.stl")
        mesh.export(path)
        return path

    def test_repair_pass_runs(self, tmp_path):
        from mcp_server.tools.optimize_mesh import run

        stl_in = self._make_stl(tmp_path)
        stl_out = str(tmp_path / "opt.stl")

        result = run(input_path=stl_in, output_path=stl_out, repair=True)

        assert result["status"] == "success"
        assert Path(stl_out).is_file()
        assert "merge_vertices" in result["operations_applied"]

    def test_simplification(self, tmp_path):
        from mcp_server.tools.optimize_mesh import run

        stl_in = self._make_stl(tmp_path)
        stl_out = str(tmp_path / "simplified.stl")

        result = run(
            input_path=stl_in,
            output_path=stl_out,
            target_faces=80,
            repair=True,
        )

        assert result["after"]["faces"] <= result["before"]["faces"]
        # Either successfully simplified or noted as skipped (fast-simplification absent)
        simplify_ops = [op for op in result["operations_applied"] if "simplify" in op]
        assert simplify_ops, "Expected at least one simplify entry in operations_applied"

    def test_no_repair_no_simplify(self, tmp_path):
        from mcp_server.tools.optimize_mesh import run

        stl_in = self._make_stl(tmp_path)
        stl_out = str(tmp_path / "passthrough.stl")

        result = run(input_path=stl_in, output_path=stl_out, repair=False, target_faces=None)

        assert result["operations_applied"] == []
        assert Path(stl_out).is_file()


# ---------------------------------------------------------------------------
# validate_mesh
# ---------------------------------------------------------------------------

class TestValidateMesh:
    def _make_watertight_stl(self, tmp_path) -> str:
        import trimesh

        mesh = trimesh.creation.box(extents=[10, 10, 10])
        path = str(tmp_path / "box.stl")
        mesh.export(path)
        return path

    def test_watertight_mesh_passes(self, tmp_path):
        from mcp_server.tools.validate_mesh import run

        stl = self._make_watertight_stl(tmp_path)
        result = run(stl_path=stl)

        assert result["is_printable"] is True
        assert result["checks"]["is_watertight"] is True
        assert result["checks"]["has_positive_volume"] is True
        assert result["geometry"]["volume"] > 0
        assert len(result["issues"]) == 0

    def test_volume_check(self, tmp_path):
        from mcp_server.tools.validate_mesh import run

        stl = self._make_watertight_stl(tmp_path)
        result = run(stl_path=stl, min_volume=1e9)  # impossibly large

        assert result["is_printable"] is False
        assert any("minimum" in issue for issue in result["issues"])

    def test_geometry_fields_present(self, tmp_path):
        from mcp_server.tools.validate_mesh import run

        stl = self._make_watertight_stl(tmp_path)
        result = run(stl_path=stl)

        geo = result["geometry"]
        for key in ("vertices", "faces", "volume", "bounds_min", "bounds_max", "dimensions"):
            assert key in geo, f"Missing geometry key: {key}"

    def test_warnings_always_present(self, tmp_path):
        from mcp_server.tools.validate_mesh import run

        stl = self._make_watertight_stl(tmp_path)
        result = run(stl_path=stl)

        # Should always include the slicer-tools advisory warning
        assert any("slicer" in w.lower() for w in result["warnings"])


# ---------------------------------------------------------------------------
# Full pipeline integration test
# ---------------------------------------------------------------------------

class TestFullPipeline:
    def test_text_basic_to_validated_stl(self, tmp_path):
        """
        Exercise the entire pipeline with the 'basic' backend (no GPU required):
          text_to_image → image_to_mesh → optimize_mesh → validate_mesh
        """
        from mcp_server.tools import text_to_image, image_to_mesh, optimize_mesh, validate_mesh

        img_path = str(tmp_path / "img.png")
        mesh_path = str(tmp_path / "mesh.stl")
        opt_path = str(tmp_path / "optimized.stl")

        # Step 1
        r1 = text_to_image.run(prompt="a simple geometric shape", output_path=img_path, backend="basic")
        assert r1["status"] == "success"
        assert Path(img_path).is_file()

        # Step 2
        r2 = image_to_mesh.run(image_path=img_path, output_path=mesh_path, downsample=16)
        assert r2["status"] == "success"
        assert Path(mesh_path).is_file()

        # Step 3
        r3 = optimize_mesh.run(input_path=mesh_path, output_path=opt_path, repair=True)
        assert r3["status"] == "success"
        assert Path(opt_path).is_file()

        # Step 4
        r4 = validate_mesh.run(stl_path=opt_path)
        assert "is_printable" in r4
        # A heightmap solid should survive the pipeline as printable
        assert r4["is_printable"] is True
