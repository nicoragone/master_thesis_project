import numpy as np
import open3d as o3d

from Dataset_processing.Lepard_high_res_clouds import (
    BODIES,
    generate_pose,
)


def test_generate_pose(tmp_path):
    """Test generation of a deformed point cloud using synthetic data."""

    src_buffer_start = []

    points = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
    ])

    for i, _ in enumerate(BODIES):
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(
            points + np.array([i, 0.0, 0.0])
        )
        src_buffer_start.append(pc)

    info_file = tmp_path / "low0_Info.txt"
    info_file.write_text(
        "Flexion = 10\n"
        "Lateral bending = 5\n"
        "Axial rotation = 3\n",
        encoding="utf-8",
    )

    result = generate_pose(
        src_buffer_start=src_buffer_start,
        bodies=BODIES,
        scale=680,
        config="low0",
        info_folder=tmp_path,
    )

    result_points = np.asarray(result.points)

    assert result_points.shape == (len(BODIES) * len(points), 3)
    assert np.isfinite(result_points).all()