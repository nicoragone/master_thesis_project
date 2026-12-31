import open3d as o3d
import glob
import numpy as np
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

# Compute mean points distances with respect to mesh centroid
def compute_centroid_distance(pc: o3d.geometry.PointCloud) -> float:
    """
    Compute the mean distance of points from the point cloud centroid.

    Args:
        pc: Input point cloud.

    Returns:
        Mean Euclidean distance from the centroid.
    """
    points = np.asarray(pc.points)
    centroid = pc.get_center()

    distances = np.linalg.norm(points - centroid, axis=1)

    return float(np.mean(distances))


def load_opensim_model(model_folder: str | Path) -> o3d.geometry.PointCloud:
    """
    Load and combine the lumbar and torso point clouds.

    Args:
        model_folder: Folder containing the OpenSim PLY files.

    Returns:
        Combined Open3D point cloud.
    """
    mesh_files = glob.glob(str(Path(model_folder) / "*.ply"))

    combined_pc = o3d.geometry.PointCloud()

    for filename in mesh_files:
        if "lumbar" in filename or "torso" in filename:
            pc = o3d.io.read_point_cloud(filename)
            combined_pc += pc

    return combined_pc


def load_segmented_model(model_folder: str | Path) -> o3d.geometry.PointCloud:
    """
    Load and combine the segmented model point clouds.

    Args:
        model_folder: Folder containing the segmented PLY files.

    Returns:
        Combined and transformed point cloud.
    """
    img_files = glob.glob(str(Path(model_folder) / "*.ply"))

    pc_img = o3d.geometry.PointCloud()

    for filename in img_files:
        if "Merged" not in filename:
            pc = o3d.io.read_point_cloud(filename)
            pc_img += pc

    transformation = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1]])

    pc_img.transform(transformation)
    pc_img.estimate_normals()

    return pc_img


def align_models(opensim_pc: o3d.geometry.PointCloud, segmented_pc: o3d.geometry.PointCloud) -> float:
    """
    Scale and align the OpenSim model with the segmented model.

    Args:
        opensim_pc: Combined OpenSim point cloud.
        segmented_pc: Segmented reference point cloud.

    Returns:
        Scale conversion factor.
    """
    d1 = compute_centroid_distance(opensim_pc)
    d2 = compute_centroid_distance(segmented_pc)

    scale_factor = d2 / d1

    print("Scale conversion factor = " + str(scale_factor))

    opensim_pc.scale(scale_factor, opensim_pc.get_center())

    opensim_pc.translate(segmented_pc.get_center() - opensim_pc.get_center() + [0, 25, 150])

    return float(scale_factor)


def save_scale_factor(infos_path: str | Path, scale_factor: float) -> None:
    """
    Append the scale conversion factor to the model information file.

    Args:
        infos_path: Path to the Infos.txt file.
        scale_factor: Scale conversion factor to save.
    """
    infos_path = Path(infos_path)
    infos_path.parent.mkdir(parents=True, exist_ok=True)

    with infos_path.open("a", encoding="utf-8") as file:
        file.write("\n" + "Scale factor = " + str(int(scale_factor)))


def main(
    opensim_folder: str | Path,
    segmented_folder: str | Path,
    infos_path: str | Path = BASE_DIR / "Dataset" / "Meshes" / "BasePose27" / "Infos.txt",
) -> None:
    """
    Load, align and visualize the spine models.

    Args:
        opensim_folder: Folder containing the OpenSim PLY files.
        segmented_folder: Folder containing the segmented model PLY files.
        infos_path: Path to the model information file.
    """

    # Load OpenSim model
    pcs = []
    combined_pc = load_opensim_model(opensim_folder)

    # Load segmented model
    pc_img = load_segmented_model(segmented_folder)
    pcs.append(pc_img)

    # Scale and align OpenSim model
    scale_factor = align_models(combined_pc, pc_img)
    pcs.append(combined_pc)

    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=75.0,
        origin=[0, 0, 0],
    )
    pcs.append(coordinate_frame)

    o3d.visualization.draw_geometries(pcs)

    # Save scale factor
    save_scale_factor(infos_path, scale_factor)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Align the OpenSim model with the segmented spine model."
    )

    parser.add_argument(
        "opensim_folder",
        type=Path,
        help="Folder containing the OpenSim PLY files.",
    )

    parser.add_argument(
        "segmented_folder",
        type=Path,
        help="Folder containing the segmented model PLY files.",
    )

    parser.add_argument(
        "--infos-path",
        type=Path,
        default=BASE_DIR / "Dataset" / "Meshes" / "BasePose27" / "Infos.txt",
        help="Path to the model information file.",
    )

    args = parser.parse_args()

    main(
        opensim_folder=args.opensim_folder,
        segmented_folder=args.segmented_folder,
        infos_path=args.infos_path,
    )