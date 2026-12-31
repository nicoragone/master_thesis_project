from pathlib import Path
import copy
import time

import numpy as np
import open3d as o3d

from TC_model_registration.utils.point_cloud import preprocess_point_cloud
from TC_model_registration.utils.registration import execute_global_registration
from TC_model_registration.utils.metrics import (
    compute_global_metrics,
    distance_preservation_error,
    compute_distance_metrics,
    compute_couple_metrics
)
from TC_model_registration.utils.visualization import show_point_clouds

from TC_model_generator.transformations import inverse_transform



# scale factor (adapt OpenSim model to the segmented one)
scale = 680
# Labels to distinguish different deformations
labels = ['low', 'medium', 'high']
# Number of configurations per deformation degree
n_configs = 30



# Prepare dataset (imposing an initial transformation)
def prepare_dataset(source, target, trans_init, voxel_size):
    source.transform(trans_init)
    source_down, source_fpfh = preprocess_point_cloud(source, voxel_size)
    target_down, target_fpfh = preprocess_point_cloud(target, voxel_size)
    return source_down, target_down, source_fpfh, target_fpfh


# Local refinement (generate points into the down-sampled clouds)
def refine_registration(source, target, result_ransac, voxel_size):
    distance_threshold = voxel_size * 0.4
    result = o3d.pipelines.registration.registration_icp(
        source, target, distance_threshold, result_ransac.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane())
    return result



def load_body_separators(info_path: Path) -> np.ndarray:
    """
    Load the point indices defining the vertebral segments.

    Args:
        info_path: Path to the file containing the segment information.

    Returns:
        Array containing the start and end indices of each segment.
    """
    separators = np.zeros((17, 2))

    with open(info_path, "r") as file:
        next(file)

        i = 0
        for line in file:
            if "Scale factor" not in line:
                _, start, end = line.split()
                separators[i, 0] = int(start)
                separators[i, 1] = int(end) + 1
                i += 1

    return separators


def merge_point_clouds(point_clouds: list[o3d.geometry.PointCloud]) -> o3d.geometry.PointCloud:
    """
    Merge a list of point clouds into a single point cloud.

    Args:
        point_clouds: List of point clouds to merge.

    Returns:
        A single merged point cloud.
    """
    merged = o3d.geometry.PointCloud()

    for point_cloud in point_clouds:
        merged += point_cloud

    return merged



def main(
    source_path: Path,
    info_path: Path,
    target_dir: Path,
    output_dir: Path,
    show_visualization: bool = False
) -> None:
    """
    Run rigid point cloud registration using RANSAC and ICP.

    Args:
        source_path: Path to the undeformed source point cloud.
        info_path: Path to the file containing body segment separators.
        target_dir: Directory containing the target point clouds.
        output_dir: Directory where evaluation results are saved.
        show_visualization: Whether to display registration results.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    filename_pre = output_dir / "Pre.txt"
    filename_out = output_dir / "RANSAC+ICP.txt"

    separators = load_body_separators(info_path)

    # Write headers into the output files
    with open(filename_out, "a") as file:
        file.write(
            "Time\tError out\tDeformation\tDist min\tDist max\t"
            "Dist mean\tstd\tRange\tRMSE\n"
        )

    with open(filename_pre, "a") as file:
        file.write(
            "Error out\tDeformation\tDist min\tDist max\t"
            "Dist mean\tstd\tRange\tRMSE\n"
        )

    # Initial transformation matrix
    trans_init = np.asarray([
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ])

    # Evaluation loop
    for label in labels:
        for num_config in range(n_configs):
            tgt_filename = target_dir / f"{label}{num_config}.ply"

            # Read source and target point clouds
            PC_src = o3d.io.read_point_cloud(str(source_path))
            PC_tgt = o3d.io.read_point_cloud(str(tgt_filename))

            # Compute metrics before registration
            error_def_in = distance_preservation_error(
                separators, PC_src, PC_src
            )

            (
                dist_min_in,
                dist_max_in,
                dist_mean_in,
                std_p2p_in,
                range_p2p_in,
                rmse_p2p_in
            ) = compute_distance_metrics(PC_src, PC_tgt)

            error_in = compute_couple_metrics(PC_src, PC_tgt)

            # Save initial results into a text file
            with open(filename_pre, "a") as file:
                file.write("\n" + str(error_in) + "\t")
                file.write(str(error_def_in) + "\t")
                file.write(str(dist_min_in) + "\t")
                file.write(str(dist_max_in) + "\t")
                file.write(str(dist_mean_in) + "\t")
                file.write(str(std_p2p_in) + "\t")
                file.write(str(range_p2p_in) + "\t")
                file.write(str(rmse_p2p_in))

            # Loading base configuration
            src_pc_buffer_start = []
            tgt_pc_buffer = []

            torso_src = o3d.geometry.PointCloud()
            torso_tgt = o3d.geometry.PointCloud()

            for i in range(separators.shape[0]):
                start = int(separators[i, 0])
                end = int(separators[i, 1])

                pc_src = o3d.geometry.PointCloud()
                pc_tgt = o3d.geometry.PointCloud()

                pc_src.points = o3d.utility.Vector3dVector(
                    np.asarray(PC_src.points)[start:end]
                )
                pc_tgt.points = o3d.utility.Vector3dVector(
                    np.asarray(PC_tgt.points)[start:end]
                )

                pc_src.estimate_normals()
                pc_tgt.estimate_normals()

                if i < 5:
                    src_pc_buffer_start.append(pc_src)
                    tgt_pc_buffer.append(pc_tgt)
                else:
                    torso_src += pc_src
                    torso_tgt += pc_tgt

            src_pc_buffer_start.append(torso_src)
            tgt_pc_buffer.append(torso_tgt)

            if show_visualization:
                show_point_clouds(
                    src_pc_buffer_start,
                    tgt_pc_buffer,
                    "Before Registration",
                    src_color=(1, 0.706, 0),
                    tgt_color=(0, 0.651, 0.929),
                    frame_size=75.0,
                    background_color=(0.141, 0.157, 0.239),
                    window_size=(1400, 1050)
                )

            # Point cloud registration buffers
            src_pc_buffer_ransac = []
            src_pc_buffer_icp = []

            # Final transformation matrix buffer
            T_buffer = []

            # Registration duration
            t_start = time.time()

            for pc_src, pc_tgt in zip(
                src_pc_buffer_start, tgt_pc_buffer
            ):
                # RANSAC
                voxel_size = scale * 0.005

                (
                    source_down,
                    target_down,
                    source_fpfh,
                    target_fpfh
                ) = prepare_dataset(
                    pc_src,
                    pc_tgt,
                    trans_init,
                    voxel_size
                )

                result_ransac = execute_global_registration(
                    source_down,
                    target_down,
                    source_fpfh,
                    target_fpfh,
                    voxel_size
                )

                pc_src_ransac = copy.deepcopy(pc_src)
                pc_src_ransac.transform(result_ransac.transformation)
                src_pc_buffer_ransac.append(pc_src_ransac)

                # ICP
                result_icp = refine_registration(
                    pc_src,
                    pc_tgt,
                    result_ransac,
                    voxel_size
                )

                pc_src_icp = copy.deepcopy(pc_src)
                pc_src_icp.transform(result_icp.transformation)
                src_pc_buffer_icp.append(pc_src_icp)

                T_buffer.append(result_icp.transformation)

                # Restore source point cloud to its original pose
                pc_src.transform(inverse_transform(trans_init))

            reg_time = time.time() - t_start

            print(
                "Registration total time: "
                + str(round(reg_time, 3))
                + " s"
            )

            # Evaluation before registration
            merged_src_start = merge_point_clouds(src_pc_buffer_start)
            merged_tgt = merge_point_clouds(tgt_pc_buffer)

            error_in = (
                1000
                * compute_global_metrics(merged_src_start, merged_tgt)
                / scale
            )

            print(
                "Evaluation metric before registration: "
                + str(error_in)
                + " mm"
            )

            if show_visualization:
                show_point_clouds(
                    src_pc_buffer_ransac,
                    tgt_pc_buffer,
                    "After RANSAC",
                    src_color=(1, 0.706, 0),
                    tgt_color=(0, 0.651, 0.929),
                    frame_size=75.0,
                    background_color=(0.141, 0.157, 0.239),
                    window_size=(1400, 1050)
                )

                show_point_clouds(
                    src_pc_buffer_icp,
                    tgt_pc_buffer,
                    "After Registration",
                    src_color=(1, 0.706, 0),
                    tgt_color=(0, 0.651, 0.929),
                    frame_size=75.0,
                    background_color=(0.141, 0.157, 0.239),
                    window_size=(1400, 1050)
                )

            # Evaluation after registration
            merged_src_icp = merge_point_clouds(src_pc_buffer_icp)

            error_out = (
                1000
                * compute_global_metrics(merged_src_icp, merged_tgt)
                / scale
            )

            print(
                "Evaluation metric after registration: "
                + str(error_out)
                + " mm"
            )

            # Compute final evaluation metrics
            PC_reg = o3d.geometry.PointCloud()

            for pc in src_pc_buffer_icp:
                PC_reg += pc

            PC_reg.estimate_normals()

            error_def = distance_preservation_error(
                separators, PC_src, PC_reg
            )

            (
                dist_min,
                dist_max,
                dist_mean,
                std_p2p,
                range_p2p,
                rmse_p2p
            ) = compute_distance_metrics(PC_reg, PC_tgt)

            err_couple_out = compute_couple_metrics(PC_reg, PC_tgt)

            # Save results into a text file
            with open(filename_out, "a") as file:
                file.write("\n" + str(reg_time) + "\t")
                file.write(str(err_couple_out) + "\t")
                file.write(str(error_def) + "\t")
                file.write(str(dist_min) + "\t")
                file.write(str(dist_max) + "\t")
                file.write(str(dist_mean) + "\t")
                file.write(str(std_p2p) + "\t")
                file.write(str(range_p2p) + "\t")
                file.write(str(rmse_p2p))


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent

    main(
        source_path=BASE_DIR / "Dataset" / "For_tests" / "Model27" / "base.ply",
        info_path=BASE_DIR / "Dataset" / "Base_meshes" / "Model27" / "Infos.txt",
        target_dir=BASE_DIR / "Dataset" / "For_tests" / "Model27",
        output_dir=BASE_DIR / "TC_model_registration" / "Results",
        show_visualization=False
    )