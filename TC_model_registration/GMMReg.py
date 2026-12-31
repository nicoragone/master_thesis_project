from pathlib import Path
import copy
import time

import numpy as np
import open3d as o3d
from probreg import l2dist_regs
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



def compute_parameters(
    error_in: float,
    src: o3d.geometry.PointCloud,
    den_params: tuple[np.ndarray, float]) -> tuple[float, float, float, float]:
    """
    Compute the empirical parameters required by GMMReg.

    The mean distance between neighboring points is calculated on the
    denormalized source point cloud. This value is then used together
    with the normalized registration error to estimate alpha and beta.

    Args:
        error_in: Initial registration error, expressed in millimeters.
        src: Normalized source point cloud.
        den_params: Original centroid and scale factor used for normalization.

    Returns:
        A tuple containing alpha, beta, delta and sigma.
    """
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

    norm_err = error_in / 100

    # Compute parameters
    alpha = (
        -0.9867 * norm_err ** 3
        + 1.4363 * norm_err ** 2
        + 0.1229 * norm_err
        + 0.4334
    ) * mean_dist

    beta = (
        58.45 * np.exp(-((norm_err - 0.004953) / 0.02732) ** 2)
        + 1.872 * np.exp(-((norm_err - 0.1501) / 0.04947) ** 2)
        + 1.055 * np.exp(-((norm_err - 0.2747) / 0.2315) ** 2)
    ) * mean_dist

    delta = 0.9 - 0.5 * norm_err
    sigma = 0.3

    print("Mean distance:", mean_dist)
    print("GMMReg parameters:")
    print("Beta =", beta)
    print("Alpha =", alpha)
    print("Sigma =", sigma)
    print("Delta =", delta)

    return alpha, beta, delta, sigma


def load_body_separators(info_path: Path) -> np.ndarray:
    """
    Load vertebral body point ranges from an Infos.txt file.

    Args:
        info_path: Path to the file containing the body separators.

    Returns:
        Array containing the start and end index of each body range.
    """
    separators = []

    with info_path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip() or "Scale factor" in line:
                continue

            _, start, end = line.split()

            separators.append((int(start), int(end) + 1))

    return np.asarray(separators, dtype=int)



def main(source_path: Path, info_path: Path, target_dir: Path, output_path: Path,
         show_visualization: bool = False) -> None:

    # Load source point cloud
    src = o3d.io.read_point_cloud(str(source_path))

    # Create output directory if it does not exist
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write header into the output file
    with output_path.open("w", encoding="utf-8") as file:
        file.write(
            "Time\tError out\tCouple error\tDeformation\tDist min\tDist max\t"
            "Dist mean\tstd\tRange\tRMSE\n"
        )

    # Load body separators
    separators = load_body_separators(info_path)

    # Registration loop
    for label in LABELS:
        for num_config in range(NUM_CONFIGS):
            tgt_filename = target_dir / f"{label}{num_config}.ply"
            tgt = o3d.io.read_point_cloud(str(tgt_filename))
            if show_visualization:
                show_point_clouds(src, tgt, "Before Registration")
            error_in = (1000* compute_global_metrics(np.asarray(src.points), np.asarray(tgt.points))/ SCALE)
            print("Evaluation metric before registration: " + str(SCALE * error_in / 1000) + " mm")

            voxel_size = SCALE * 0.01

            starting_time = time.time()
            src_down, src_fpfh = preprocess_point_cloud(src, voxel_size)
            tgt_down, tgt_fpfh = preprocess_point_cloud(tgt, voxel_size)
            # Rigid pre-alignement for high-deformed clouds
            if error_in > 60.0:
                result_ransac = execute_global_registration(src_down, tgt_down,
                                                            src_fpfh, tgt_fpfh,
                                                            voxel_size)
                src_ransac = copy.deepcopy(src_down)
                src_ransac.transform(result_ransac.transformation)
                # Deformable point clouds normalization
                src_norm, src_center, src_factor = normalize_point_cloud(copy.deepcopy(src_ransac))
            else:
                src_norm, src_center, src_factor = normalize_point_cloud(copy.deepcopy(src_down))
            tgt_norm, tgt_center, tgt_factor = normalize_point_cloud(copy.deepcopy(tgt_down))
            # Registration parameters
            a, b, d, s = compute_parameters(error_in, src_norm, (src_center, src_factor))
            # GMMReg registration
            tf_param = l2dist_regs.registration_gmmreg(
                np.asarray(src_norm.points), np.asarray(tgt_norm.points),
                tf_type_name="nonrigid", alpha = a, beta = b, delta = d, sigma = s
            )
            reg_pts = tf_param.transform(np.asarray(src_norm.points))
            src_def_down = o3d.geometry.PointCloud()
            src_def_down.points = o3d.utility.Vector3dVector(
                denormalize_points(reg_pts, tgt_center, tgt_factor)
            )
            src_def = copy.deepcopy(src)
            src_def.points =  o3d.utility.Vector3dVector(propagate_deformation(
                np.asarray(src_down.points),
                np.asarray(src_def_down.points),
                np.asarray(src_def.points),
                k=6
            ))
            src_def.estimate_normals()
            reg_time = time.time() - starting_time
            print("Registration total time: " + str(int(reg_time / 60)) + " min " + str(int(reg_time % 60)) + " s")
            error_out = compute_global_metrics(np.asarray(src_def.points), np.asarray(tgt.points))
            print("Global evaluation metric after registration: " + str(error_out) + " mm")
            # show_point_clouds(src_def, tgt, "After Registration")
            # src_def.translate(np.array([0, 0, 0.2 * scale]))
            # show_point_clouds(src_def, tgt, "After GMMReg registration - Separated clouds")

            # Compute evaluation metrics
            dist_min, dist_max, dist_mean, std_p2p, range_p2p, rmse_p2p = compute_distance_metrics(np.asarray(src_def.points), np.asarray(tgt.points))
            error_def = distance_preservation_error(separators, np.asarray(src.points), np.asarray(src_def.points))
            err_couple_out = compute_couple_metrics(np.asarray(src_def.points), np.asarray(tgt.points))


            # Save results into the output file
            with output_path.open("a", encoding="utf-8") as file:
                file.write(
                    f"{reg_time}\t"
                    f"{error_out}\t"
                    f"{err_couple_out}\t"
                    f"{error_def}\t"
                    f"{dist_min}\t"
                    f"{dist_max}\t"
                    f"{dist_mean}\t"
                    f"{std_p2p}\t"
                    f"{range_p2p}\t"
                    f"{rmse_p2p}\n"
                )


if __name__ == "__main__":
    print(
        "GMMReg requires source, info, target and output paths. "
        "Call main() with the corresponding Path arguments."
    )