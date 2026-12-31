from pathlib import Path
import copy
import time

import numpy as np
import open3d as o3d
from probreg import cpd
from scipy.spatial import cKDTree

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


# Registration configuration
SCALE = 680
LABELS = ["low", "medium", "high"]
NUM_CONFIGS = 30

# Directory configuration
BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "Results"



def optimized_registration(error_in: float, src: o3d.geometry.PointCloud, tgt: o3d.geometry.PointCloud,
                           den_params: tuple[np.ndarray, float]) -> o3d.geometry.PointCloud:
    """
    Perform non-rigid CPD registration with automatic lambda optimization.

    The regularization parameter lambda is optimized using the Golden Section
    Search algorithm. The beta parameter is estimated from the mean distance
    between neighboring source points.

    Args:
        error_in: Initial registration error.
        src: Normalized source point cloud.
        tgt: Normalized target point cloud.
        den_params: Original centroid and scaling factor used for
            denormalization.

    Returns:
        Deformed source point cloud in the original coordinate system.
    """
    # Compute beta from the mean distance between neighboring points.
    src_down = o3d.geometry.PointCloud()
    src_down.points = o3d.utility.Vector3dVector(
        denormalize_points(
            np.asarray(src.points),
            den_params[0],
            den_params[1]
        )
    )

    tree = cKDTree(np.asarray(src_down.points))
    distances, _ = tree.query(np.asarray(src_down.points), k=6)

    mean_dist = np.mean(distances[:, 1:])
    print("Mean distance:", mean_dist)

    beta = (
        -0.5749 * (error_in / 100) ** 3
        - 1.2169 * (error_in / 100) ** 2
        + 4.5134 * error_in / 100
        + 0.00727
    ) * mean_dist

    # Golden Section Search setup.
    invphi = (np.sqrt(5) - 1) / 2
    tol = 0.001

    lambda_low = 0.1
    lambda_up = 5.0

    def compute_error(lambda_value: float) -> tuple[float, o3d.geometry.PointCloud]:
        """
        Compute the registration error for a given lambda value.

        Args:
            lambda_value: Regularization parameter for CPD.

        Returns:
            Registration error and denormalized deformed source point cloud.
        """
        tf_param, _, _ = cpd.registration_cpd(
            src,
            tgt,
            tf_type_name="nonrigid",
            w=0.05,
            beta=beta,
            lmd=lambda_value,
            maxiter=100,
            tol=1e-5
        )

        reg_pts = tf_param.transform(np.asarray(src.points))

        src_def = o3d.geometry.PointCloud()
        src_def.points = o3d.utility.Vector3dVector(
            denormalize_points(
                reg_pts,
                den_params[0],
                den_params[1]
            )
        )

        tgt_den = o3d.geometry.PointCloud()
        tgt_den.points = o3d.utility.Vector3dVector(
            denormalize_points(
                np.asarray(tgt.points),
                den_params[0],
                den_params[1]
            )
        )

        error = (
            1000 * compute_global_metrics(src_def, tgt_den) / SCALE
        )

        return error, src_def

    # Initialize the two internal points of the search interval.
    c = lambda_up - invphi * (lambda_up - lambda_low)
    d = lambda_low + invphi * (lambda_up - lambda_low)

    f_c, src_c = compute_error(c)
    f_d, src_d = compute_error(d)

    prev_best = min(f_c, f_d)

    # Golden Section Search optimization loop.
    while True:
        if f_c < f_d:
            lambda_up = d

            d, f_d, src_d = c, f_c, src_c

            c = lambda_up - invphi * (lambda_up - lambda_low)
            f_c, src_c = compute_error(c)

        else:
            lambda_low = c

            c, f_c, src_c = d, f_d, src_d

            d = lambda_low + invphi * (lambda_up - lambda_low)
            f_d, src_d = compute_error(d)

        current_best = min(f_c, f_d)

        if abs(prev_best - current_best) < tol:
            break

        prev_best = current_best

    # Select the best registration result.
    if f_c < f_d:
        lambda_opt = c
        src_def = src_c
    else:
        lambda_opt = d
        src_def = src_d

    print("CPD parameters:")
    print("Beta =", beta)
    print("Lambda =", lambda_opt)

    return src_def



def load_body_separators(info_path: Path) -> np.ndarray:
    """
    Load the point indices delimiting the anatomical body segments.

    Args:
        info_path: Path to the file containing the segment information.

    Returns:
        Array containing the start and end indices of each segment.
    """
    separators = []

    with info_path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip() or "Scale factor" in line:
                continue

            _, start, end = line.split()
            separators.append((int(start), int(end) + 1))

    return np.asarray(separators, dtype=int)


def main(
    source_path: Path,
    info_path: Path,
    target_dir: Path,
    output_path: Path,
    show_visualization: bool = False
) -> None:
    """
    Run non-rigid CPD registration on all target configurations.

    Args:
        source_path: Path to the original source point cloud.
        info_path: Path to the file containing anatomical segment indices.
        target_dir: Directory containing the target point clouds.
        output_path: Path where registration results are saved.
        show_visualization: Whether to display point cloud visualizations.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    separators = load_body_separators(info_path)
    src = o3d.io.read_point_cloud(str(source_path))

    with output_path.open("w", encoding="utf-8") as file:
        file.write(
            "Time\tCouple error\tDeformation\tDist min\tDist max\t"
            "Dist mean\tstd\tRange\tRMSE"
        )

    for label in LABELS:
        for num_config in range(NUM_CONFIGS):
            target_path = target_dir / f"{label}{num_config}.ply"
            tgt = o3d.io.read_point_cloud(str(target_path))

            error_in = 1000 * compute_global_metrics(src, tgt) / SCALE

            print(
                "Evaluation metric before registration: "
                f"{SCALE * error_in / 1000} mm"
            )

            voxel_size = SCALE * 0.01

            starting_time = time.time()

            src_down, src_fpfh = preprocess_point_cloud(src, voxel_size)
            tgt_down, tgt_fpfh = preprocess_point_cloud(tgt, voxel_size)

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

                src_norm, _, _ = normalize_point_cloud(src_ransac)

            else:
                src_norm, _, _ = normalize_point_cloud(
                    copy.deepcopy(src_down)
                )

            tgt_norm, tgt_center, tgt_factor = normalize_point_cloud(
                copy.deepcopy(tgt_down)
            )

            src_def_down = optimized_registration(
                error_in,
                src_norm,
                tgt_norm,
                (tgt_center, tgt_factor)
            )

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

            error_out = compute_global_metrics(src_def, tgt)

            print(
                "Global evaluation metric after registration: "
                f"{error_out} mm"
            )

            if show_visualization:
                show_point_clouds(
                    src_def,
                    tgt,
                    "After CPD Registration",
                    src_color=(0, 1, 0),
                    tgt_color=(0.5, 0, 0.5),
                    frame_size=75,
                    background_color=(0.1, 0.1, 0.1)
                )

            dist_min, dist_max, dist_mean, std_p2p, range_p2p, rmse_p2p = (
                compute_distance_metrics(src_def, tgt)
            )

            error_def = distance_preservation_error(
                separators,
                src,
                src_def
            )

            err_couple_out = compute_couple_metrics(src_def, tgt)

            with output_path.open("a", encoding="utf-8") as file:
                file.write(
                    f"\n{reg_time}\t"
                    f"{err_couple_out}\t"
                    f"{error_def}\t"
                    f"{dist_min}\t"
                    f"{dist_max}\t"
                    f"{dist_mean}\t"
                    f"{std_p2p}\t"
                    f"{range_p2p}\t"
                    f"{rmse_p2p}"
                )


if __name__ == "__main__":
    print(
        "NonRigid CPD requires source, info, target and output paths. "
        "Call main() with the corresponding Path arguments."
    )