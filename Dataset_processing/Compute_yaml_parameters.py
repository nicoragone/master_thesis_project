import numpy as np
from pathlib import Path

# Data files
models = ['14', '20', '21', '25', '27']
splits = ['train', 'train', 'train', 'val', '4DMatch']
labels = ['low', 'medium', 'high']

BASE_DIR = Path(__file__).resolve().parent.parent


def compute_volume_bounds(dataset_root: str | Path, models: list[str], splits: list[str],
                          labels: list[str]) -> list[list[float]]:
    """
    Compute the global spatial bounds of the dataset point clouds.

    Args:
        dataset_root: Root folder containing the dataset splits.
        models: Model identifiers.
        splits: Dataset splits associated with the models.
        labels: Deformation labels.

    Returns:
        Global volume bounds with a 10% margin.
    """
    minX, maxX = np.inf, -np.inf
    minY, maxY = np.inf, -np.inf
    minZ, maxZ = np.inf, -np.inf

    dataset_root = Path(dataset_root)

    for model, split in zip(models, splits):
        num_configs = 30 if split == "4DMatch" else 200

        for label in labels:
            for num_config in range(num_configs):

                filename = (
                    dataset_root
                    / split
                    / f"Model{model}"
                    / f"{label}{num_config}.npz"
                )

                data = np.load(filename)

                src_pts = data["s_pc"]
                tgt_pts = data["t_pc"]

                pc_matrix = np.vstack((src_pts, tgt_pts))

                Xmin, Xmax = np.min(pc_matrix[:, 0]), np.max(pc_matrix[:, 0])
                Ymin, Ymax = np.min(pc_matrix[:, 1]), np.max(pc_matrix[:, 1])
                Zmin, Zmax = np.min(pc_matrix[:, 2]), np.max(pc_matrix[:, 2])

                if Xmin < minX:
                    minX = Xmin
                if Xmax > maxX:
                    maxX = Xmax

                if Ymin < minY:
                    minY = Ymin
                if Ymax > maxY:
                    maxY = Ymax

                if Zmin < minZ:
                    minZ = Zmin
                if Zmax > maxZ:
                    maxZ = Zmax

    rangeX = maxX - minX
    rangeY = maxY - minY
    rangeZ = maxZ - minZ

    vol_bounds = [
        [
            minX - 0.1 * rangeX,
            minY - 0.1 * rangeY,
            minZ - 0.1 * rangeZ,
        ],
        [
            maxX + 0.1 * rangeX,
            maxY + 0.1 * rangeY,
            maxZ + 0.1 * rangeZ,
        ],
    ]

    vol_bounds = [[float(x) for x in row] for row in vol_bounds]

    return vol_bounds


def main() -> None:
    """Compute and display the dataset volume bounds."""
    dataset_root = (
    BASE_DIR
    / "Dataset"
    / "4D_Match_dataset_heavy"
    / "split"
    / "split"
    )

    vol_bounds = compute_volume_bounds(
        dataset_root,
        models,
        splits,
        labels,
    )

    print("Parameters to insert into YAML file:")
    print("\nVolume bounds:", vol_bounds)


if __name__ == "__main__":
    main()