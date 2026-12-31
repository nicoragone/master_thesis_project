"""Functions for loading and saving 3D meshes."""

from pathlib import Path
import open3d as o3d


def save_meshes(meshes: list[o3d.geometry.TriangleMesh], bodies: list[str], output_folder: str | Path) -> Path:
    """
    Save individual meshes and their combined geometry.

    Args:
        meshes: Meshes to export.
        bodies: Names associated with each mesh.
        output_folder: Destination directory.

    Returns:
        Path to the exported combined mesh.
    """
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)

    combined_mesh = o3d.geometry.TriangleMesh()

    for name, mesh in zip(bodies, meshes):
        mesh_file = output_path / f"{name}.ply"
        o3d.io.write_triangle_mesh(str(mesh_file), mesh)
        combined_mesh += mesh

    combined_mesh.compute_vertex_normals()
    combined_mesh.compute_triangle_normals()

    output_file = output_path / f"{output_path.name}_merged.ply"
    o3d.io.write_triangle_mesh(str(output_file), combined_mesh)

    return output_file