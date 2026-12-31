"""Tests for mesh input/output operations."""

import open3d as o3d

from TC_model_generator.mesh_io import save_meshes


def test_save_meshes(tmp_path) -> None:
    """Check that individual and combined meshes are correctly saved."""
    mesh_l5 = o3d.geometry.TriangleMesh.create_box(width=1.0, height=1.0, depth=1.0)

    mesh_l4 = o3d.geometry.TriangleMesh.create_box(width=2.0, height=2.0, depth=2.0)

    meshes = [mesh_l5, mesh_l4]
    bodies = ["L5", "L4"]

    output_file = save_meshes(meshes=meshes, bodies=bodies, output_folder=tmp_path / "test_output")

    # Check that individual mesh files exist.
    assert (tmp_path / "test_output" / "L5.ply").exists()
    assert (tmp_path / "test_output" / "L4.ply").exists()

    # Check that the combined mesh exists.
    assert output_file.exists()
    assert output_file.name == "test_output_merged.ply"

    # Check that the combined mesh can be loaded.
    combined_mesh = o3d.io.read_triangle_mesh(str(output_file))

    assert len(combined_mesh.vertices) == (len(mesh_l5.vertices) + len(mesh_l4.vertices))
    assert len(combined_mesh.triangles) > 0
