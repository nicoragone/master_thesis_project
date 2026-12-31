
from pathlib import Path
import copy

import numpy as np
import open3d as o3d
from scipy.io import loadmat

from TC_model_registration.utils.deformation import propagate_deformation


# Processing configuration
LABELS = ["low", "medium", "high"]
NUM_CONFIGS = 30
NUM_NEIGHBORS = 6


def process_configuration(
    config: str,
    source_cloud: o3d.geometry.PointCloud,
    medium_cloud: o3d.geometry.PointCloud,
    mat_dir: Path,
    output_dir: Path
) -> None:
    """
    Transfer an N-ICP deformation to a high-resolution point cloud.

    Args:
        config: Configuration identifier (e.g. low0, medium0, high0).
        source_cloud: Original high-resolution point cloud.
        medium_cloud: Original medium-resolution point cloud.
        mat_dir: Directory containing N-ICP MAT files.
        output_dir: Directory where deformed PLY files are saved.
    """
    # Load the deformed medium-resolution points
    mat_path = mat_dir / f"{config}.mat"
    data = loadmat(mat_path)

    deformed_points = data["src_def_pts"]

    medium_deformed = o3d.geometry.PointCloud()
    medium_deformed.points = o3d.utility.Vector3dVector(deformed_points)
    medium_deformed.estimate_normals()

    # Propagate deformation to the high-resolution point cloud
    high_deformed = copy.deepcopy(source_cloud)

    propagated_points = propagate_deformation(
        np.asarray(medium_cloud.points),
        np.asarray(medium_deformed.points),
        np.asarray(source_cloud.points),
        k=NUM_NEIGHBORS
    )

    high_deformed.points = o3d.utility.Vector3dVector(propagated_points)
    high_deformed.estimate_normals()

    # Save the deformed high-resolution point cloud
    output_path = output_dir / f"{config}.ply"
    o3d.io.write_point_cloud(str(output_path), high_deformed)


def main(
    source_path: Path,
    medium_path: Path,
    mat_dir: Path,
    output_dir: Path
) -> None:
    """
    Generate high-resolution point clouds from N-ICP deformations.

    Args:
        source_path: Path to the original high-resolution point cloud.
        medium_path: Path to the original medium-resolution point cloud.
        mat_dir: Directory containing N-ICP MAT files.
        output_dir: Directory where high-resolution PLY files are saved.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load original high-resolution source point cloud
    source_cloud = o3d.io.read_point_cloud(str(source_path))
    source_cloud.estimate_normals()

    # Load original medium-resolution source point cloud
    medium_cloud = o3d.io.read_point_cloud(str(medium_path))
    medium_cloud.estimate_normals()

    # Process all deformation configurations
    for label in LABELS:
        for i in range(NUM_CONFIGS):
            config = f"{label}{i}"

            process_configuration(
                config=config,
                source_cloud=source_cloud,
                medium_cloud=medium_cloud,
                mat_dir=mat_dir,
                output_dir=output_dir
            )


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent

    main(
        source_path=BASE_DIR / "Dataset" / "Base_meshes" / "Model27" / "Merged.ply",
        medium_path=BASE_DIR / "Dataset" / "Clouds_for_lepard" / "Model27" / "base.ply",
        mat_dir=BASE_DIR / "Dataset" / "Lepard_nr_icp_results",
        output_dir=BASE_DIR / "Dataset" / "For_tests" / "Lepard"
    )
