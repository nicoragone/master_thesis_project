import numpy as np
import open3d as o3d
from TC_model_registration.GMMReg import normalize_point_cloud
from TC_model_registration.GMMReg import denormalize_points
from TC_model_registration.GMMReg import compute_global_metrics
from TC_model_registration.GMMReg import compute_parameters
from TC_model_registration.GMMReg import propagate_deformation
from TC_model_registration.GMMReg import distance_preservation_error
from TC_model_registration.GMMReg import compute_distance_metrics
from TC_model_registration.GMMReg import compute_couple_metrics
from TC_model_registration.GMMReg import load_body_separators


def test_normalize_point_cloud():
    """Test point cloud normalization and preservation of the input."""
    points = np.array([
        [1.0, 1.0, 1.0],
        [3.0, 1.0, 1.0],
        [1.0, 3.0, 1.0],
        [1.0, 1.0, 3.0]
    ])

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    normalized, centroid, scale = normalize_point_cloud(pcd)

    normalized_points = np.asarray(normalized.points)
    original_points = np.asarray(pcd.points)

    assert np.allclose(np.mean(normalized_points, axis=0), 0.0)
    assert np.isclose(np.max(np.linalg.norm(normalized_points, axis=1)), 1.0)
    assert np.allclose(original_points, points)
    assert np.allclose(centroid, [1.5, 1.5, 1.5])
    assert np.isclose(scale, np.sqrt(2.75))

def test_denormalize_points():
    """Test restoration of point coordinates."""
    original_points = np.array([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0]
    ])

    centroid = np.array([2.0, 3.0, 4.0])
    scale = 2.0

    normalized_points = (original_points - centroid) / scale

    restored_points = denormalize_points(
        normalized_points,
        centroid,
        scale
    )

    assert np.allclose(restored_points, original_points)


def test_compute_global_metrics():
    """Test mean nearest-neighbor distance between two point clouds."""
    source_points = np.array([
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0]
    ])

    target_points = np.array([
        [1.0, 0.0, 0.0],
        [3.0, 0.0, 0.0]
    ])

    source = o3d.geometry.PointCloud()
    source.points = o3d.utility.Vector3dVector(source_points)

    target = o3d.geometry.PointCloud()
    target.points = o3d.utility.Vector3dVector(target_points)

    distance = compute_global_metrics(source, target)

    assert np.isclose(distance, 1.0)



def test_compute_parameters():
    """Test empirical GMMReg parameter computation."""
    points = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0]
    ])

    src = o3d.geometry.PointCloud()
    src.points = o3d.utility.Vector3dVector(points)

    den_params = (np.array([0.0, 0.0, 0.0]), 1.0)

    alpha, beta, delta, sigma = compute_parameters(
        error_in=10.0,
        src=src,
        den_params=den_params
    )

    parameters = np.array([alpha, beta, delta, sigma])

    assert parameters.shape == (4,)
    assert np.all(np.isfinite(parameters))
    assert sigma == 0.3
    assert np.isclose(delta, 0.85)



def test_propagate_deformation():
    """Test deformation propagation using inverse distance weighting."""
    low_res_src = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ])

    displacement = np.array([1.0, 2.0, 3.0])
    low_res_deformed = low_res_src + displacement

    high_res_points = np.array([
        [0.2, 0.2, 0.2],
        [0.5, 0.3, 0.1]
    ])

    deformed_points = propagate_deformation(
        low_res_src,
        low_res_deformed,
        high_res_points,
        k=3
    )

    expected_points = high_res_points + displacement

    assert np.allclose(deformed_points, expected_points)



def test_distance_preservation_error():
    """Test distance preservation after a rigid translation."""
    original_points = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0]
    ])

    translation = np.array([3.0, 2.0, 1.0])
    deformed_points = original_points + translation

    original = o3d.geometry.PointCloud()
    original.points = o3d.utility.Vector3dVector(original_points)

    deformed = o3d.geometry.PointCloud()
    deformed.points = o3d.utility.Vector3dVector(deformed_points)

    # Two segments: points 0-3 and points 4-5
    idxs = np.array([
        [0, 4],
        [4, 6]
    ])

    error = distance_preservation_error(
        idxs,
        original,
        deformed
    )

    assert np.isclose(error, 0.0)



def test_compute_distance_metrics():
    """Test nearest-neighbor distance metrics between two point clouds."""
    source_points = np.array([
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [4.0, 0.0, 0.0]
    ])

    target_points = np.array([
        [1.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [5.0, 0.0, 0.0]
    ])

    source = o3d.geometry.PointCloud()
    source.points = o3d.utility.Vector3dVector(source_points)

    target = o3d.geometry.PointCloud()
    target.points = o3d.utility.Vector3dVector(target_points)

    metrics = compute_distance_metrics(source, target)

    expected = (1.0, 1.0, 1.0, 0.0, 0.0, 1.0)

    assert np.allclose(metrics, expected)



def test_compute_couple_metrics():
    """Test mean distance between corresponding points."""
    source_points = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0]
    ])

    target_points = np.array([
        [1.0, 0.0, 0.0],
        [1.0, 2.0, 0.0],
        [2.0, 0.0, 3.0]
    ])

    source = o3d.geometry.PointCloud()
    source.points = o3d.utility.Vector3dVector(source_points)

    target = o3d.geometry.PointCloud()
    target.points = o3d.utility.Vector3dVector(target_points)

    metric = compute_couple_metrics(source, target)

    expected = (1.0 + 2.0 + 3.0) / 3.0

    assert np.isclose(metric, expected)



def test_load_body_separators(tmp_path):
    """Test loading body separators from a synthetic Infos.txt file."""
    info_path = tmp_path / "Infos.txt"

    info_path.write_text(
        "Scale factor 680\n"
        "L5 0 99\n"
        "L4 100 199\n"
        "L3 200 299\n",
        encoding="utf-8"
    )

    separators = load_body_separators(info_path)

    expected = np.array([
        [0, 100],
        [100, 200],
        [200, 300]
    ])

    np.testing.assert_array_equal(separators, expected)