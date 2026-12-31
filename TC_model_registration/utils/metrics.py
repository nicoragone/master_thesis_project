import numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial import cKDTree
import open3d as o3d


def _to_numpy(points: np.ndarray | o3d.geometry.PointCloud) -> np.ndarray:
    """Convert a point cloud or an array into a NumPy array."""
    if isinstance(points, o3d.geometry.PointCloud):
        return np.asarray(points.points)

    return np.asarray(points)


def compute_global_metrics(src: np.ndarray | o3d.geometry.PointCloud, tgt: np.ndarray | o3d.geometry.PointCloud) -> float:
    """
    Compute the mean nearest-neighbor distance between two point clouds.

    Args:
        src: Source point coordinates.
        tgt: Target point coordinates.

    Returns:
        Mean nearest-neighbor distance from source to target.
    """
    src = _to_numpy(src)
    tgt = _to_numpy(tgt)
    tree = cKDTree(tgt)
    distances, _ = tree.query(src, k=1)

    return float(np.mean(distances))



def distance_preservation_error(idxs: np.ndarray, original: np.ndarray | o3d.geometry.PointCloud,
                                deformed: np.ndarray | o3d.geometry.PointCloud) -> float:
    """
    Compute the mean squared relative distance error for each body segment.

    The function compares pairwise Euclidean distances between corresponding
    points in the original and deformed point clouds.

    Args:
        idxs: Array containing the start and end indices of each body segment.
        original: Original point coordinates.
        deformed: Deformed point coordinates.

    Returns:
        Mean squared relative distance error across all body segments.
    """

    original = _to_numpy(original)
    deformed = _to_numpy(deformed)

    errors = np.zeros(idxs.shape[0])

    for i in range(idxs.shape[0]):
        start = int(idxs[i, 0])
        end = int(idxs[i, 1])

        orig_pts = original[start:end, :]
        def_pts = deformed[start:end, :]

        orig_dist = pdist(orig_pts, metric="euclidean")
        def_dist = pdist(def_pts, metric="euclidean")

        valid = orig_dist > 1e-8

        rel_error = (
            (def_dist[valid] - orig_dist[valid]) / orig_dist[valid]
        ) ** 2

        errors[i] = np.mean(rel_error)

    return float(np.mean(errors))



def compute_distance_metrics(source: np.ndarray | o3d.geometry.PointCloud, target: np.ndarray | o3d.geometry.PointCloud) -> tuple[float, float, float, float, float, float]:
    """
    Compute nearest-neighbor distance metrics between two point clouds.

    For each point in the source cloud, the nearest point in the target
    cloud is identified using a KDTree.

    Args:
        source: Source point coordinates.
        target: Target point coordinates.

    Returns:
        A tuple containing:
            - Minimum distance.
            - Maximum distance.
            - Mean distance.
            - Standard deviation of distances.
            - Distance range.
            - Root mean square error (RMSE).
    """

    source = _to_numpy(source)
    target = _to_numpy(target)

    source_points = np.asarray(source, dtype=np.float32)
    target_points = np.asarray(target)

    # Prepare KDTree for efficient query
    tree = cKDTree(target_points)
    dists, _ = tree.query(source_points, k=1)

    # Point-to-point metrics
    std_p2p = np.std(dists)
    dist_min = np.min(dists)
    dist_max = np.max(dists)
    dist_mean = np.mean(dists)
    range_p2p = dist_max - dist_min
    rmse_p2p = np.sqrt(np.mean(dists ** 2))

    return (float(dist_min), float(dist_max), float(dist_mean), float(std_p2p), float(range_p2p), float(rmse_p2p))



def compute_couple_metrics(src: np.ndarray | o3d.geometry.PointCloud, tgt: np.ndarray | o3d.geometry.PointCloud) -> float:
    """
    Compute the mean Euclidean distance between corresponding points
    in two point clouds.

    Args:
        src: Source point coordinates.
        tgt: Target point coordinates, with corresponding point ordering.

    Returns:
        Mean Euclidean distance between corresponding points.
    """

    # Find distances between corresponding points
    src = _to_numpy(src)
    tgt = _to_numpy(tgt)
    dists = np.linalg.norm(src - tgt, axis=1)

    return float(np.mean(dists))