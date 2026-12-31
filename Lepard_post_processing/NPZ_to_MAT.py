
from pathlib import Path

import numpy as np
from scipy.io import savemat


def convert_correspondences(
    input_path: Path,
    output_path: Path
) -> None:
    """
    Convert correspondence data from NPZ to MAT format.

    The two columns of the correspondence array are swapped.

    Args:
        input_path: Path to the input NPZ file.
        output_path: Path to the output MAT file.
    """
    data = np.load(input_path)
    correspondences = data["correspondences"]

    # Swap the two correspondence columns
    converted_data = np.array(
        [
            [correspondences[i, 1], correspondences[i, 0]]
            for i in range(correspondences.shape[0])
        ],
        dtype=object
    )

    savemat(
        output_path,
        {"correspondences": converted_data}
    )


def main(input_path: Path, output_path: Path) -> None:
    """
    Convert the Lepard correspondence file from NPZ to MAT.

    Args:
        input_path: Path to the input correspondence archive.
        output_path: Path to the generated MAT file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    convert_correspondences(input_path, output_path)


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent

    main(
        input_path=BASE_DIR / "LepardTests" / "2711" / "correspondences.npz",
        output_path=BASE_DIR / "Lepard_post_processing" / "correspondences.mat"
    )
