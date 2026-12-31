
from pathlib import Path
import copy

import numpy as np
import open3d as o3d

from TC_model_registration.utils.deformation import propagate_deformation


# Processing configuration
NUM_PREDICTIONS = 90
NUM_NEIGHBORS = 6


def process_prediction(
    prediction_path: Path,
    source_cloud: o3d.geometry.PointCloud
) -> o3d.geometry.PointCloud:
    """
    Transfer a Lepard deformation to a medium-resolution point cloud.

    Args:
        prediction_path: Path to the Lepard prediction NPZ file.
        source_cloud: Original medium-resolution point cloud.

    Returns:
        Deformed medium-resolution point cloud.
    """
    data = np.load(prediction_path)

    # Load the predicted source points
    src_pts = data["s_pcd"].squeeze()

    src = o3d.geometry.PointCloud()
    src.points = o3d.utility.Vector3dVector(src_pts)
    src.estimate_normals()

    # Align the predicted source with the original source cloud
    offset = source_cloud.get_center() - src.get_center()
    src.translate(offset)

    # Apply the predicted deformation and rigid transformation
    flow = data["s2t_flow"].squeeze()
    rotation = data["R"].squeeze()
    translation = data["t"].squeeze()

    deformed_points = src_pts + flow
    deformed_points = (rotation @ deformed_points.T).T + translation

    src_deformed = o3d.geometry.PointCloud()
    src_deformed.points = o3d.utility.Vector3dVector(deformed_points)
    src_deformed.estimate_normals()
    src_deformed.translate(offset)

    # Propagate deformation to the medium-resolution point cloud
    source_deformed = copy.deepcopy(source_cloud)

    propagated_points = propagate_deformation(
        np.asarray(src.points),
        np.asarray(src_deformed.points),
        np.asarray(source_cloud.points),
        k=NUM_NEIGHBORS
    )

    source_deformed.points = o3d.utility.Vector3dVector(propagated_points)
    source_deformed.estimate_normals()

    return source_deformed


def main(
    predictions_dir: Path,
    source_path: Path,
    output_dir: Path
) -> None:
    """
    Generate medium-resolution point clouds from Lepard predictions.

    Args:
        predictions_dir: Directory containing Lepard NPZ predictions.
        source_path: Path to the original medium-resolution point cloud.
        output_dir: Directory where deformed point clouds are saved.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load the original medium-resolution source point cloud
    source_cloud = o3d.io.read_point_cloud(str(source_path))
    source_cloud.estimate_normals()

    # Process all Lepard predictions
    for i in range(NUM_PREDICTIONS):
        prediction_path = predictions_dir / f"prediction_{i}.npz"

        deformed_cloud = process_prediction(
            prediction_path,
            source_cloud
        )

        output_path = output_dir / f"prediction_{i}.ply"
        o3d.io.write_point_cloud(str(output_path), deformed_cloud)


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent

    main(
        predictions_dir=BASE_DIR / "LepardTests" / "2711" / "test_results",
        source_path=BASE_DIR / "Dataset" / "Clouds_for_lepard" / "Model27" / "base.ply",
        output_dir=BASE_DIR / "LepardTests" / "2711_med_res"
    )
