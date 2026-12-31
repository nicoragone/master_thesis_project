import numpy as np
import open3d as o3d

from Dataset_processing.generate_dataset import generate_sample


def test_generate_sample(tmp_path):
    """Test generation of a single synthetic dataset sample."""

    # Create synthetic source point cloud
    src_points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
        ]
    )

    tgt_points = src_points + np.array([1.0, 2.0, 3.0])

    src_pc = o3d.geometry.PointCloud()
    src_pc.points = o3d.utility.Vector3dVector(src_points)

    tgt_pc = o3d.geometry.PointCloud()
    tgt_pc.points = o3d.utility.Vector3dVector(tgt_points)

    tgt_path = tmp_path / "target.ply"
    o3d.io.write_point_cloud(str(tgt_path), tgt_pc)

    # Create synthetic vector field file
    vector_field = np.ones((10, 3))

    vec_filename = tmp_path / "target_info.txt"
    np.savetxt(
        vec_filename,
        np.vstack((np.zeros((5, 3)), vector_field)),
        delimiter="\t",
    )

    filename_out = tmp_path / "sample"

    generate_sample(
        src_pc=src_pc,
        tgt_path=tgt_path,
        vec_filename=vec_filename,
        filename_out=filename_out,
    )

    # Load generated sample
    data = np.load(f"{filename_out}.npz")

    assert data["s_pc"].shape == (10, 3)
    assert data["t_pc"].shape == (10, 3)
    assert data["s2t_flow"].shape == (10, 3)
    assert data["correspondences"].shape == (10, 2)
    assert data["rot"].shape == (3, 3)
    assert data["trans"].shape == (3, 1)
    assert data["metric_index"].shape == (1, 1)

    np.testing.assert_array_equal(
        data["s2t_flow"],
        vector_field.astype(np.float32),
    )