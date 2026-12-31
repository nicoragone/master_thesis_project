
import numpy as np
from scipy.spatial import cKDTree


def propagate_deformation(
    low_res_src: np.ndarray,
    low_res_deformed: np.ndarray,
    high_res_points: np.ndarray,
    k: int = 3
) -> np.ndarray:
    """
    Propagate deformation from a low-resolution point cloud
    to a high-resolution point cloud using inverse distance weighting.

    Args:
        low_res_src: Original low-resolution point coordinates.
        low_res_deformed: Deformed low-resolution point coordinates.
        high_res_points: Original high-resolution point coordinates.
        k: Number of nearest neighbors used for interpolation.

    Returns:
        High-resolution point coordinates after deformation propagation.
    """
    tree = cKDTree(low_res_src)
    distances, indices = tree.query(high_res_points, k=k)

    # Weights based on inverse distance
    weights = 1.0 / (distances + 1e-8)
    weights = weights / np.sum(weights, axis=1, keepdims=True)

    # Weighted deformation
    displacements = low_res_deformed[indices] - low_res_src[indices]
    weighted_displacements = np.sum(
        displacements * weights[:, :, np.newaxis],
        axis=1
    )

    return high_res_points + weighted_displacements