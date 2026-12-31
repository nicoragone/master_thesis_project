import copy
import nibabel as nib
import numpy as np
from skimage import measure
import open3d as o3d
from scipy import ndimage
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent


def load_nifti_data(
    nifti_path: str | Path,
) -> tuple[nib.spatialimages.SpatialImage, np.ndarray, tuple[float, ...]]:
    """
    Load a NIfTI image and retrieve its voxel data and voxel spacing.

    Args:
        nifti_path: Path to the NIfTI file to load.

    Returns:
        A tuple containing the loaded image, its voxel data, and voxel spacing.
    """
    img = nib.load(str(nifti_path))
    data = img.get_fdata()
    voxel_size = img.header.get_zooms()

    return img, data, voxel_size


def create_mesh_from_mask(mask: np.ndarray, smoothing_iterations: int = 3,) -> o3d.geometry.TriangleMesh:
    """
    Create and smooth a triangle mesh from a binary segmentation mask.
    Args:
        mask: Binary 3D mask representing a segmented anatomical structure.
        smoothing_iterations: Number of simple smoothing iterations to apply.
    Returns:
        An Open3D triangle mesh with computed and oriented normals.
    """
    vertices, faces, normals, _ = measure.marching_cubes(~mask, level=0.5,)
    normals = normals.astype(np.float64)

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices.astype(np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(faces.astype(np.int32))
    mesh.vertex_normals = o3d.utility.Vector3dVector(normals)
    mesh.triangle_normals = o3d.utility.Vector3dVector(normals)

    mesh = mesh.filter_smooth_simple(number_of_iterations=smoothing_iterations)
    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()
    mesh.orient_triangles()

    return mesh


def generate_meshes(data: np.ndarray, lumbars: list[str], torso: list[str], min_voxels: int = 250,) -> (
        tuple)[list[o3d.geometry.TriangleMesh], o3d.geometry.TriangleMesh, o3d.geometry.TriangleMesh,
    np.ndarray,]:
    """
    Generate lumbar and thoracic meshes from a labeled 3D volume.
    Args:
        data: 3D segmentation volume containing integer labels.
        lumbars: Lumbar vertebra labels, ordered from L5 to L1.
        torso: Thoracic vertebra labels, ordered from T12 to T1.
        min_voxels: Minimum component size used to filter the segmentation.
    Returns:
        A tuple containing the lumbar meshes, the aggregated thoracic mesh,
        the complete mesh, and the vertex index separators.
    """
    threshold = np.max(data)
    start = 0

    idx_separators = np.zeros((len(lumbars) + len(torso), 2))

    lumbar_meshes = []
    torso_mesh = o3d.geometry.TriangleMesh()
    total_mesh = o3d.geometry.TriangleMesh()

    # Generate lumbar vertebra meshes
    for i, body in enumerate(lumbars):
        mask = data == threshold

        labeled_mask, num = ndimage.label(mask)
        sizes = ndimage.sum(mask, labeled_mask, range(num + 1),)
        component_labels = np.where(sizes > min_voxels)[0]
        component_labels = component_labels[component_labels != 0]

        mask = np.isin(labeled_mask, component_labels)
        mesh = create_mesh_from_mask(mask)

        lumbar_meshes.append(mesh)

        end = start + len(mesh.vertices) - 1
        idx_separators[i, 0] = start
        idx_separators[i, 1] = end

        total_mesh += mesh

        threshold -= 1
        start += len(mesh.vertices)

    # Generate thoracic vertebra meshes
    for i, body in enumerate(torso):
        mask = data == threshold

        labeled_mask, num = ndimage.label(mask)

        sizes = ndimage.sum(mask, labeled_mask, range(num + 1),)

        component_labels = np.where(sizes > min_voxels)[0]
        component_labels = component_labels[component_labels != 0]

        mask = np.isin(labeled_mask, component_labels)

        mesh = create_mesh_from_mask(mask)

        end = start + len(mesh.vertices) - 1
        idx_separators[i + len(lumbars), 0] = start
        idx_separators[i + len(lumbars), 1] = end

        torso_mesh += mesh

        threshold -= 1
        start += len(mesh.vertices)

    total_mesh += torso_mesh

    return lumbar_meshes, torso_mesh, total_mesh, idx_separators


# Model bodies
LUMBARS = ["L5", "L4", "L3", "L2", "L1"]
TORSO = ["T12", "T11", "T10", "T9", "T8", "T7", "T6", "T5", "T4", "T3", "T2", "T1",]

MIN_VOXELS = 250


OUTPUT_FOLDER = (
    BASE_DIR
    / "Dataset"
    / "Meshes"
    / "BasePose25"
)


def main(
    nifti_path: str | Path,
    output_folder: str | Path = OUTPUT_FOLDER,
) -> None:
    """Run the complete vertebral mesh generation workflow."""
    # Load NIfTI image and retrieve voxel information
    img, data, voxel_size = load_nifti_data(nifti_path)

    # Generate vertebral meshes
    lumbar_meshes, torso_mesh, total_mesh, idx_separators = (generate_meshes(data=data,
                                                                             lumbars=LUMBARS,
                                                                             torso=TORSO,
                                                                             min_voxels=MIN_VOXELS,))

    print(idx_separators)

    # Prepare meshes for visualization
    mesh_visual = lumbar_meshes.copy()
    mesh_visual.append(torso_mesh)

    coordinate_frame = (o3d.geometry.TriangleMesh.create_coordinate_frame(size=75.0, origin=[0, 0, 0]))

    meshes_to_visualize = mesh_visual + [coordinate_frame]

    o3d.visualization.draw_geometries(
        meshes_to_visualize,
        window_name="3D Segmentation Model",
        mesh_show_back_face=True,
        width=900,
        height=700,
    )

    # Create output directory if it does not exist
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    # Save individual meshes
    body_names = LUMBARS + ["Torso"]

    for body, mesh in zip(body_names, mesh_visual):
        filename_out = output_folder / f"{body}.ply"

        mesh.compute_vertex_normals()
        mesh.compute_triangle_normals()
        mesh.orient_triangles()

        o3d.io.write_triangle_mesh(str(filename_out), mesh)

    # Align and save the merged mesh
    transform = np.array(
[
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 1],
        ]
    )

    total_mesh.transform(transform)
    total_mesh.compute_vertex_normals()
    total_mesh.compute_triangle_normals()
    total_mesh.orient_triangles()

    merged_path = output_folder / "Merged.ply"
    o3d.io.write_triangle_mesh(str(merged_path), total_mesh)

    # Save vertebral vertex index separators
    separators_path = output_folder / "Infos.txt"

    with separators_path.open("w", encoding="utf-8") as file:
        body_names = LUMBARS + TORSO

        for i, body in enumerate(body_names):
            start, end = idx_separators[i]

            file.write(f"{body}\t{int(start)}\t{int(end)}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate vertebral meshes from a NIfTI segmentation."
    )

    parser.add_argument(
        "nifti_path",
        type=Path,
        help="Path to the input NIfTI file.",
    )

    parser.add_argument(
        "--output-folder",
        type=Path,
        default=OUTPUT_FOLDER,
        help="Directory where generated meshes will be saved.",
    )

    args = parser.parse_args()

    main(
        nifti_path=args.nifti_path,
        output_folder=args.output_folder,
    )