"""Tests for new spine model operations."""

import numpy as np
import open3d as o3d
from TC_model_generator.new_spine import compute_centroid_distance
from TC_model_generator.new_spine import load_opensim_model
from TC_model_generator.new_spine import load_segmented_model
from TC_model_generator.new_spine import align_models
from TC_model_generator.new_spine import save_scale_factor


def test_compute_centroid_distance() -> None:
    """Check mean distance from the point cloud centroid."""
    points = np.array([
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0]])
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(points)
    distance = compute_centroid_distance(pc)
    assert np.isclose(distance, 1.0)


def test_load_opensim_model(tmp_path) -> None:
    """Check loading and combining OpenSim point clouds."""

    pc_lumbar = o3d.geometry.PointCloud()
    pc_lumbar.points = o3d.utility.Vector3dVector(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))

    pc_torso = o3d.geometry.PointCloud()
    pc_torso.points = o3d.utility.Vector3dVector(
        np.array([[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]]))

    pc_other = o3d.geometry.PointCloud()
    pc_other.points = o3d.utility.Vector3dVector(
        np.array([[5.0, 5.0, 5.0]]))

    o3d.io.write_point_cloud(str(tmp_path / "lumbar.ply"), pc_lumbar)
    o3d.io.write_point_cloud(str(tmp_path / "torso.ply"), pc_torso)
    o3d.io.write_point_cloud(str(tmp_path / "other.ply"), pc_other)

    combined_pc = load_opensim_model(str(tmp_path))

    assert len(combined_pc.points) == 4


def test_load_segmented_model(tmp_path) -> None:
    """Check loading and coordinate transformation of the segmented model."""

    pc_l5 = o3d.geometry.PointCloud()
    pc_l5.points = o3d.utility.Vector3dVector(
        np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [3.0, 4.0, 5.0]]))

    pc_merged = o3d.geometry.PointCloud()
    pc_merged.points = o3d.utility.Vector3dVector(np.array([[10.0, 10.0, 10.0]]))

    o3d.io.write_point_cloud(str(tmp_path / "L5.ply"), pc_l5)
    o3d.io.write_point_cloud(str(tmp_path / "Merged.ply"), pc_merged)

    result = load_segmented_model(str(tmp_path))

    expected_points = np.array([[2.0, 3.0, 1.0], [3.0, 4.0, 2.0], [4.0, 5.0, 3.0]])

    actual_points = np.asarray(result.points)

    assert actual_points.shape == expected_points.shape
    assert np.allclose(actual_points, expected_points)


def test_align_models() -> None:
    """Check scaling and alignment of the OpenSim point cloud."""

    opensim_points = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]])

    segmented_points = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]])

    opensim_pc = o3d.geometry.PointCloud()
    opensim_pc.points = o3d.utility.Vector3dVector(opensim_points)

    segmented_pc = o3d.geometry.PointCloud()
    segmented_pc.points = o3d.utility.Vector3dVector(segmented_points)

    scale_factor = align_models(opensim_pc, segmented_pc)

    assert np.isclose(scale_factor, 2.0)

    expected_center = segmented_pc.get_center() + [0, 25, 150]

    assert np.allclose(opensim_pc.get_center(), expected_center)


def test_save_scale_factor(tmp_path) -> None:
    """Check that the scale factor is appended to the information file."""
    infos_path = tmp_path / "Infos.txt"
    infos_path.write_text("Model information")

    save_scale_factor(infos_path, 2.5)

    assert infos_path.read_text() == "Model information\nScale factor = 2"