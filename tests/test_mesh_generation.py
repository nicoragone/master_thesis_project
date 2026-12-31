import numpy as np
import open3d as o3d

from TC_model_generator.Mesh_generation import create_mesh_from_mask, generate_meshes


def test_create_mesh_from_mask() -> None:
    """Test mesh generation from a synthetic 3D binary mask."""

    # Create a synthetic 3D binary volume
    mask = np.zeros((20, 20, 20), dtype=bool)
    mask[5:15, 5:15, 5:15] = True

    # Generate the mesh
    mesh = create_mesh_from_mask(mask)

    # Check that the output is an Open3D triangle mesh
    assert isinstance(mesh, o3d.geometry.TriangleMesh)

    # Check that the mesh contains vertices and triangles
    assert len(mesh.vertices) > 0
    assert len(mesh.triangles) > 0

    # Check that the vertex coordinates are finite
    vertices = np.asarray(mesh.vertices)
    assert np.isfinite(vertices).all()

    # Check that the triangle indices are valid
    triangles = np.asarray(mesh.triangles)
    assert triangles.min() >= 0
    assert triangles.max() < len(vertices)


def test_generate_meshes() -> None:
    """Test vertebral mesh generation using a synthetic labeled volume."""
    # Create a synthetic 3D volume with 17 separate labeled cubes.
    data = np.zeros((80, 80, 80), dtype=np.uint8)
    labels = list(range(17, 0, -1))

    positions = [
        (z, y, x)
        for z in (2, 20, 38)
        for y in (2, 20, 38, 56)
        for x in (2, 20, 38, 56)
    ]

    for label, (z, y, x) in zip(labels, positions):
        data[z:z + 8, y:y + 8, x:x + 8] = label

    lumbars = ["L5", "L4", "L3", "L2", "L1"]
    torso = ["T12", "T11", "T10", "T9", "T8", "T7", "T6", "T5", "T4", "T3", "T2", "T1"]

    lumbar_meshes, torso_mesh, total_mesh, idx_separators = (
        generate_meshes(
            data=data,
            lumbars=lumbars,
            torso=torso,
            min_voxels=250,
        )
    )

    # Check the number of generated meshes.
    assert len(lumbar_meshes) == len(lumbars)
    assert isinstance(torso_mesh, o3d.geometry.TriangleMesh)
    assert isinstance(total_mesh, o3d.geometry.TriangleMesh)

    # Check that all generated meshes contain geometry.
    for mesh in lumbar_meshes + [torso_mesh, total_mesh]:
        assert len(mesh.vertices) > 0
        assert len(mesh.triangles) > 0

    # Check the separator array dimensions.
    assert idx_separators.shape == (len(lumbars) + len(torso), 2)

    # Check that vertex ranges are valid and consecutive.
    expected_start = 0
    for start, end in idx_separators:
        assert start == expected_start
        assert end >= start
        expected_start = int(end) + 1

    # Check that all vertices of the merged mesh are accounted for.
    assert expected_start == len(total_mesh.vertices)