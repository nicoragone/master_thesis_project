from pathlib import Path
import open3d as o3d


BASE_DIR = Path(__file__).resolve().parent.parent

SERIES = ["00", "14", "20", "21", "25", "27"]

DATASET_ROOT = (
    BASE_DIR
    / "Dataset"
    / "Meshes"
    / "Models"
)


def convert_mesh_to_point_cloud(
    series: list[str],
    dataset_root: Path,
) -> None:
    """Convert base meshes into point clouds for each model series."""

    for serie in series:
        filename_mesh = (
            dataset_root / serie / "BasePose" / "Merged.ply"
        )

        mesh = o3d.io.read_triangle_mesh(str(filename_mesh))
        mesh.compute_vertex_normals()
        mesh.compute_triangle_normals()

        point_cloud = o3d.geometry.PointCloud()
        point_cloud.points = mesh.vertices
        point_cloud.normals = mesh.vertex_normals

        filename_pc = dataset_root / serie / "base.ply"

        o3d.io.write_point_cloud(str(filename_pc), point_cloud)


def main() -> None:
    """Convert all base meshes into point clouds."""

    convert_mesh_to_point_cloud(SERIES, DATASET_ROOT)


if __name__ == "__main__":
    main()