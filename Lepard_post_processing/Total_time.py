
from pathlib import Path

import numpy as np
from scipy.io import loadmat


# Processing configuration
LABELS = ["low", "medium", "high"]
NUM_CONFIGS = 30
NUM_PREDICTIONS = len(LABELS) * NUM_CONFIGS



def load_nicp_times(filename: Path) -> dict[str, float]:
    """
    Load N-ICP execution times from a MATLAB file.

    Args:
        filename: Path to the MAT file containing N-ICP times.

    Returns:
        Dictionary mapping prediction identifiers to execution times.
    """
    data = loadmat(filename, squeeze_me=True)
    times = data["times"]

    return {
        str(row[0]): float(row[1])
        for row in times
    }



def compute_total_times(
    lepard_dir: Path,
    nicp_times: dict[str, float]
) -> dict[str, float]:
    """
    Compute total Lepard and N-ICP execution times.

    Args:
        lepard_dir: Directory containing Lepard timing NPZ files.
        nicp_times: Dictionary containing N-ICP execution times.

    Returns:
        Dictionary mapping prediction identifiers to total times.
    """
    total_times = {}

    for i in range(NUM_PREDICTIONS):
        prediction = f"prediction_{i}"
        filename = lepard_dir / f"{prediction}_time.npz"

        data = np.load(filename)
        lepard_time = float(data["registration_time"])

        total_times[prediction] = (
            lepard_time + nicp_times[prediction]
        )

    return total_times


def reorder_times(
    total_times: dict[str, float],
    correspondences_path: Path
) -> np.ndarray:
    """
    Reorder total execution times according to deformation configurations.

    Args:
        total_times: Dictionary containing total prediction times.
        correspondences_path: Path to the correspondence NPZ file.

    Returns:
        Array containing execution times ordered by label and configuration.
    """
    data = np.load(correspondences_path)
    correspondences = dict(data["correspondences"])

    config_times = {}

    for i in range(NUM_PREDICTIONS):
        prediction = f"prediction_{i}"
        config = correspondences[str(i)]

        config_times[config] = total_times[prediction]

    ordered_times = np.zeros(NUM_PREDICTIONS)

    for i, label in enumerate(LABELS):
        for j in range(NUM_CONFIGS):
            config = f"{label}{j}"
            ordered_times[NUM_CONFIGS * i + j] = config_times[config]

    return ordered_times


def main(
    nicp_times_path: Path,
    lepard_dir: Path,
    correspondences_path: Path,
    output_path: Path
) -> None:
    """
    Calculate and save total Lepard and N-ICP execution times.

    Args:
        nicp_times_path: Path to the N-ICP timing MAT file.
        lepard_dir: Directory containing Lepard timing files.
        correspondences_path: Path to the correspondence NPZ file.
        output_path: Path to the output NPZ file.
    """
    nicp_times = load_nicp_times(nicp_times_path)

    total_times = compute_total_times(
        lepard_dir,
        nicp_times
    )

    ordered_times = reorder_times(
        total_times,
        correspondences_path
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        output_path,
        times=ordered_times
    )


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent

    main(
        nicp_times_path=BASE_DIR / "Dataset" / "Lepard_nr_icp_results" / "times_nicp.mat",
        lepard_dir=BASE_DIR / "LepardTests" / "Times" / "test_results",
        correspondences_path=BASE_DIR / "LepardTests" / "2711" / "correspondences.npz",
        output_path=BASE_DIR / "LepardTests" / "post_nicp_times.npz"
    )
