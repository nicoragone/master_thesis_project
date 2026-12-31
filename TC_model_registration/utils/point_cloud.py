import numpy as np
import open3d as o3d


def preprocess_point_cloud(pcd: o3d.geometry.PointCloud, voxel_size: float) -> tuple[o3d.geometry.PointCloud, o3d.pipelines.registration.Feature]:
    """
    Downsample a point cloud and compute its FPFH features.

    Args:
        pcd: Input point cloud.
        voxel_size: Voxel size used for downsampling.

    Returns:
        A tuple containing the downsampled point cloud and its FPFH features.
    """
    pcd_down = pcd.voxel_down_sample(voxel_size)

    radius_normal = voxel_size * 2
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius_normal,
            max_nn=30
        )
    )

    radius_feature = voxel_size * 5
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius_feature,
            max_nn=100
        )
    )

    return pcd_down, pcd_fpfh


def normalize_point_cloud(pcd: o3d.geometry.PointCloud) -> tuple[o3d.geometry.PointCloud, np.ndarray, float]:
    """
    Normalize a point cloud using its centroid and maximum radial distance.

    Args:
        pcd: Input point cloud.

    Returns:
        A tuple containing the normalized point cloud, its original centroid,
        and the scale factor used for normalization.
    """
    points = np.asarray(pcd.points).copy()

    centroid = np.mean(points, axis=0)
    points -= centroid

    scale_factor = np.max(np.linalg.norm(points, axis=1))
    points /= scale_factor

    normalized_pcd = o3d.geometry.PointCloud()
    normalized_pcd.points = o3d.utility.Vector3dVector(points)

    return normalized_pcd, centroid, scale_factor


def denormalize_points(points: np.ndarray, centroid: np.ndarray, scale_factor: float) -> np.ndarray:
    """
    Restore points to their original coordinate system.

    Args:
        points: Normalized points.
        centroid: Original point cloud centroid.
        scale_factor: Scale factor used during normalization.

    Returns:
        Points expressed in the original coordinate system.
    """
    return points * scale_factor + centroid
