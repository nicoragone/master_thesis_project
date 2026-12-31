import random
from pathlib import Path
import numpy as np
import open3d as o3d


BASE_DIR = Path(__file__).resolve().parent.parent

# Read point clouds
OUT_BASE = BASE_DIR / "Dataset" / "4D_Match_dataset_heavy" / "split" / "split"
models = ['14', '20', '21', '25', '27']
scales = [769, 763, 750, 642, 680]
splits = ['train', 'train', 'train', 'val', '4DMatch']
labels = ['low', 'medium', 'high']

def generate_sample(src_pc: o3d.geometry.PointCloud, tgt_path: Path, vec_filename: Path,
                    filename_out: Path) -> None:
    """Generate and save a single point cloud registration sample."""

    tgt_pc = o3d.io.read_point_cloud(str(tgt_path))

    # Extract numpy array points
    src_pts = np.asarray(src_pc.points).copy()
    tgt_pts = np.asarray(tgt_pc.points).copy()

    centroid = tgt_pts.mean(axis=0)

    # Centering clouds with respect to the target centroid
    src_pts -= centroid
    tgt_pts -= centroid


    vector_field = np.loadtxt(
        vec_filename,
        delimiter="\t",
        skiprows=5,
    )

    # Defining global rotation matrix and translation vector
    R = np.eye(3, dtype=np.float64)
    t = np.asarray([[0.0], [0.0], [0.0]], dtype=np.float64)

    # Defining point correspondences
    correspondences = np.column_stack(
        (
            np.arange(src_pts.shape[0]),
            np.arange(src_pts.shape[0]),
        )
    )

    # Overlap rate
    overlap_rate = 1.0

    # Metric index
    metric_index = np.array(
        random.sample(
            range(src_pts.shape[0]),
            int(0.1 * src_pts.shape[0]),
        )
    ).reshape(-1, 1)

    # Saving data dictionary
    np.savez_compressed(
        filename_out,
        s_pc=src_pts.astype(np.float32),
        t_pc=tgt_pts.astype(np.float32),
        s2t_flow=vector_field.astype(np.float32),
        correspondences=correspondences.astype(np.int64),
        s_overlap_rate=np.float64(overlap_rate),
        rot=R,
        trans=t,
        metric_index=metric_index.astype(np.int64),
    )


def main() -> None:
    """Generate the dataset from the point cloud configurations."""
    # Read point clouds
    for serie, split in zip(models, splits):
        src_folder = (
                        BASE_DIR
                        / "Dataset"
                        / "Clouds_for_lepard"
                        / f"Model{serie}"
                    )

        src_path = src_folder / "base.ply"
        src_pc = o3d.io.read_point_cloud(str(src_path))
        folder_out = OUT_BASE / split / f"Model{serie}"
        folder_out.mkdir(parents=True, exist_ok=True)
        for label in labels:
            for num_config in range(200):
                tgt_path = src_folder / f"{label}{num_config}.ply"
                vec_filename = src_folder / f"{label}{num_config}_info.txt"
                filename_out = folder_out / f"{label}{num_config}"

                generate_sample(
                    src_pc=src_pc,
                    tgt_path=tgt_path,
                    vec_filename=vec_filename,
                    filename_out=filename_out,
                )

if __name__ == "__main__":
    main()