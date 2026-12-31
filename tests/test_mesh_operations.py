
"""Tests for the kinematic mesh operations."""

import numpy as np
import open3d as o3d

from TC_model_generator.mesh_operations import update_meshes


def create_test_mesh() -> o3d.geometry.TriangleMesh:
    """Create a simple synthetic mesh for testing."""
    mesh = o3d.geometry.TriangleMesh.create_box(
        width=10.0,
        height=10.0,
        depth=10.0,
    )
    mesh.compute_vertex_normals()
    return mesh


def test_update_meshes_without_transformations() -> None:
    """Check that a mesh remains unchanged when all inputs are zero."""
    mesh = create_test_mesh()

    original_vertices = np.asarray(mesh.vertices).copy()

    update_meshes(
        meshes=[mesh],
        bodies=["L5"],
        original_vertices=[original_vertices.copy()],
        angles=(0.0, 0.0, 0.0),
        global_angles=(0.0, 0.0, 0.0),
        positions=(0.0, 0.0, 0.0),
    )

    updated_vertices = np.asarray(mesh.vertices)

    np.testing.assert_allclose(
        updated_vertices,
        original_vertices,
        atol=1e-8,
    )


def test_update_meshes_with_rotation() -> None:
    """Check that a non-zero rotation changes mesh vertex coordinates."""
    mesh = create_test_mesh()

    original_vertices = np.asarray(mesh.vertices).copy()

    update_meshes(
        meshes=[mesh],
        bodies=["L5"],
        original_vertices=[original_vertices.copy()],
        angles=(30.0, 0.0, 0.0),
        global_angles=(0.0, 0.0, 0.0),
        positions=(0.0, 0.0, 0.0),
    )

    updated_vertices = np.asarray(mesh.vertices)

    assert not np.allclose(
        updated_vertices,
        original_vertices,
    )


def test_update_meshes_produces_finite_coordinates() -> None:
    """Check that transformed vertex coordinates are finite."""
    mesh = create_test_mesh()

    original_vertices = np.asarray(mesh.vertices).copy()

    update_meshes(
        meshes=[mesh],
        bodies=["L5"],
        original_vertices=[original_vertices.copy()],
        angles=(20.0, 10.0, 15.0),
        global_angles=(5.0, 5.0, 5.0),
        positions=(1.0, 1.0, 1.0),
    )

    updated_vertices = np.asarray(mesh.vertices)

    assert np.isfinite(updated_vertices).all()
