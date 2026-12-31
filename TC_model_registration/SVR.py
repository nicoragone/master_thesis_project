from pathlib import Path
import copy
import time

import numpy as np
import open3d as o3d
from probreg import l2dist_regs

from TC_model_registration.utils.point_cloud import (
    preprocess_point_cloud,
    normalize_point_cloud,
    denormalize_points
)
from TC_model_registration.utils.registration import execute_global_registration
from TC_model_registration.utils.deformation import propagate_deformation
from TC_model_registration.utils.metrics import (
    compute_global_metrics,
    distance_preservation_error,
    compute_distance_metrics,
    compute_couple_metrics
)
from TC_model_registration.utils.visualization import show_point_clouds


# scale conversion factor
scale = 680
# Deformation degrees
labels = ['low', 'medium', 'high']
# Number of configurations per deformation degree
num_configs = 30



def get_registration_parameters(error_in):
    norm_err = error_in / 100
    # Alpha law
    if norm_err <= 0.68:
        a = 1.63e15 * np.exp(-((norm_err - 3.4215) / 0.4731) ** 2) + 2.9892 * np.exp(-((norm_err - 0.2184) / 0.1818) ** 2)
    else:
        a = np.exp(-45.77 * norm_err + 31.376) + 3
    # Beta law
    b = 0.5143 * np.exp(-((norm_err - 0.5872) / 0.0406) ** 2) + 0.2755 * np.exp(-((norm_err - 0.327) / 0.0506) ** 2) + 0.04
    return a, b


def load_body_separators(info_path: Path) -> np.ndarray:
    """
    Load the point indices defining the vertebral segments.

    Args:
        info_path: Path to the file containing segment information.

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



def main(
    source_path: Path,
    info_path: Path,
    target_dir: Path,
    output_dir: Path,
    show_visualization: bool = False
) -> None:
    """
    Run non-rigid point cloud registration using SVR.

    Args:
        source_path: Path to the undeformed source point cloud.
        info_path: Path to the file containing body segment separators.
        target_dir: Directory containing the target point clouds.
        output_dir: Directory where registration results are saved.
        show_visualization: Whether to display registration results.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    filename_out = output_dir / "SVR.txt"
    separators = load_body_separators(info_path)

    # Load source point cloud
    src = o3d.io.read_point_cloud(str(source_path))
    src.estimate_normals()

    # Write header into the output file
    with open(filename_out, "a") as file:
        file.write(
            "Time\tError out\tDeformation\tDist min\tDist max\t"
            "Dist mean\tstd\tRange\tRMSE\n"
        )

    # Registration loop
    for label in labels:
        for num_config in range(num_configs):

            # Load target point cloud
            target_path = target_dir / f"{label}{num_config}.ply"
            tgt = o3d.io.read_point_cloud(str(target_path))
            tgt.estimate_normals()

            if show_visualization:
                show_point_clouds(
                    src,
                    tgt,
                    "Before Registration",
                    src_color=(0.459, 0.98, 0.38),
                    tgt_color=(0.459, 0.063, 0.49),
                    frame_size=100.0,
                    background_color=(0.078, 0.212, 0.212),
                    window_size=(1400, 1050)
                )

            # Evaluate initial registration error
            error_in = 1000 * compute_global_metrics(src, tgt) / scale

            print(
                "Evaluation metric before registration: "
                f"{scale * error_in / 1000} mm"
            )

            voxel_size = scale * 0.01

            # Preprocess point clouds
            src_down, src_fpfh = preprocess_point_cloud(src, voxel_size)
            tgt_down, tgt_fpfh = preprocess_point_cloud(tgt, voxel_size)

            # Rigid pre-alignment for highly deformed clouds
            if error_in > 60.0:
                result_ransac = execute_global_registration(
                    src_down,
                    tgt_down,
                    src_fpfh,
                    tgt_fpfh,
                    voxel_size
                )

                src_ransac = copy.deepcopy(src_down)
                src_ransac.transform(result_ransac.transformation)

                src_norm, src_center, src_factor = normalize_point_cloud(
                    copy.deepcopy(src_ransac)
                )

            else:
                src_norm, src_center, src_factor = normalize_point_cloud(
                    copy.deepcopy(src_down)
                )

            tgt_norm, tgt_center, tgt_factor = normalize_point_cloud(
                copy.deepcopy(tgt_down)
            )

            # Compute registration parameters
            a, b = get_registration_parameters(error_in)

            print("SVR registration parameters:")
            print("Alpha =", a)
            print("Beta =", b)

            # SVR registration
            starting_time = time.time()

            tf_param = l2dist_regs.registration_svr(
                np.asarray(src_norm.points),
                np.asarray(tgt_norm.points),
                tf_type_name="nonrigid",
                maxiter=2,
                alpha=a,
                beta=b
            )

            reg_pts = tf_param.transform(np.asarray(src_norm.points))

            reg_pts = denormalize_points(
                reg_pts,
                tgt_center,
                tgt_factor
            )

            src_def_down = o3d.geometry.PointCloud()
            src_def_down.points = o3d.utility.Vector3dVector(reg_pts)

            # Propagate deformation to the original high-resolution cloud
            src_def = copy.deepcopy(src)

            src_def.points = o3d.utility.Vector3dVector(
                propagate_deformation(
                    np.asarray(src_down.points),
                    np.asarray(src_def_down.points),
                    np.asarray(src_def.points),
                    k=6
                )
            )

            src_def.estimate_normals()

            reg_time = time.time() - starting_time

            print(
                "Registration total time: "
                f"{int(reg_time / 60)} min {int(reg_time % 60)} s"
            )

            # Evaluate registration results
            error_out = compute_global_metrics(src_def, tgt)

            print(
                "Global evaluation metric after registration: "
                f"{error_out} mm"
            )

            if show_visualization:
                show_point_clouds(
                    src_def,
                    tgt,
                    "After Registration",
                    src_color=(0.459, 0.98, 0.38),
                    tgt_color=(0.459, 0.063, 0.49),
                    frame_size=100.0,
                    background_color=(0.078, 0.212, 0.212),
                    window_size=(1400, 1050)
                )

            # Compute registration metrics
            (
                dist_min,
                dist_max,
                dist_mean,
                std_p2p,
                range_p2p,
                rmse_p2p
            ) = compute_distance_metrics(src_def, tgt)

            error_def = distance_preservation_error(
                separators,
                src,
                src_def
            )

            err_couple_out = compute_couple_metrics(src_def, tgt)

            # Save registration results
            with open(filename_out, "a") as file:
                file.write(f"\n{reg_time}\t")
                file.write(f"{err_couple_out}\t")
                file.write(f"{error_def}\t")
                file.write(f"{dist_min}\t")
                file.write(f"{dist_max}\t")
                file.write(f"{dist_mean}\t")
                file.write(f"{std_p2p}\t")
                file.write(f"{range_p2p}\t")
                file.write(f"{rmse_p2p}")


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent

    main(
        source_path=BASE_DIR / "Dataset" / "For_tests" / "Model27" / "base.ply",
        info_path=BASE_DIR / "Dataset" / "Base_meshes" / "Model27" / "Infos.txt",
        target_dir=BASE_DIR / "Dataset" / "For_tests" / "Model27",
        output_dir=BASE_DIR / "TC_model_registration" / "Results",
        show_visualization=False
    )