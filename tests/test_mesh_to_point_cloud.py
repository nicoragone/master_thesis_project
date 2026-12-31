
import numpy as np
import open3d as o3d

from Dataset_processing.mesh_to_point_cloud import convert_mesh_to_point_cloud


def test_convert_mesh_to_point_cloud(tmp_path):
    """Test conversion of a triangular mesh into a point cloud."""

    # Create a temporary directory and a synthetic mesh
    series_folder = tmp_path / "00" / "BasePose"
    series_folder.mkdir(parents=True)

    mesh = o3d.geometry.TriangleMesh()

    mesh.vertices = o3d.utility.Vector3dVector(
        np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ])
    )

    mesh.triangles = o3d.utility.Vector3iVector(
        np.array([[0, 1, 2]])
    )

    filename_mesh = series_folder / "Merged.ply"
    o3d.io.write_triangle_mesh(str(filename_mesh), mesh)

    # Convert the mesh into a point cloud
    convert_mesh_to_point_cloud(
        series=["00"],
        dataset_root=tmp_path,
    )

    # Load the generated point cloud
    filename_pc = tmp_path / "00" / "base.ply"
    result = o3d.io.read_point_cloud(str(filename_pc))

    # Check the result
    assert filename_pc.exists()
    assert len(result.points) == 3
    assert len(result.normals) == 3
    assert np.isfinite(np.asarray(result.points)).all()
    assert np.isfinite(np.asarray(result.normals)).all()