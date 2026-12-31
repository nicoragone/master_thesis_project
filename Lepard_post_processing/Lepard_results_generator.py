from pathlib import Path

import numpy as np
import open3d as o3d

from TC_model_registration.utils.metrics import (
    distance_preservation_error,
    compute_distance_metrics,
    compute_couple_metrics
)


# Registration configuration
LABELS = ["low", "medium", "high"]
NUM_CONFIGS = 30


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
    lepard_dir: Path,
    target_dir: Path,
    output_dir: Path
) -> None:
    """
    Generate registration metrics for Lepard point cloud results.

    Args:
        source_path: Path to the original source point cloud.
        info_path: Path to the file containing body segment separators.
        lepard_dir: Directory containing Lepard source point clouds.
        target_dir: Directory containing high-resolution target point clouds.
        output_dir: Directory where registration metrics are saved.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    filename_out = output_dir / "Lepard.txt"

    # Load original source point cloud
    source = o3d.io.read_point_cloud(str(source_path))

    # Load body segment separators
    separators = load_body_separators(info_path)

    # Write header into the output file
    with open(filename_out, "w") as file:
        file.write(
            "Error out\tDeformation\tDist min\tDist max\t"
            "Dist mean\tstd\tRange\tRMSE"
        )

    # Process registration results
    for label in LABELS:
        for i in range(NUM_CONFIGS):

            # Load deformed source point cloud
            source_file = lepard_dir / f"{label}{i}.ply"
            src = o3d.io.read_point_cloud(str(source_file))

            # Load target point cloud
            target_file = target_dir / f"{label}{i}.ply"
            tgt = o3d.io.read_point_cloud(str(target_file))

            # Compute registration metrics
            (
                dist_min,
                dist_max,
                dist_mean,
                std_p2p,
                range_p2p,
                rmse_p2p
            ) = compute_distance_metrics(src, tgt)

            error_def = distance_preservation_error(
                separators,
                source,
                src
            )

            err_couple_out = compute_couple_metrics(src, tgt)

            # Save registration results
            with open(filename_out, "a") as file:
                file.write(f"\n{err_couple_out}\t")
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
        lepard_dir=BASE_DIR / "Dataset" / "For_tests" / "Lepard",
        target_dir=BASE_DIR / "Dataset" / "Clouds_for_lepard_high_res" / "Model27",
        output_dir=BASE_DIR / "TC_model_registration" / "Results"
    )