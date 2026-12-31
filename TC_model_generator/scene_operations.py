"""
Functions for setting up and managing the Open3D visualization scene.
"""

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering


def setup_scene(scene_widget: gui.SceneWidget, meshes: list[o3d.geometry.TriangleMesh],
    bodies: list[str], factor: float,) -> None:
    """
    Set up the Open3D scene, coordinate frame and camera.

    Args:
        scene_widget: Open3D scene widget.
        meshes: Meshes to display.
        bodies: Names associated with the meshes.
        factor: Scale factor used to configure the coordinate frame
            and camera position.
    """
    scene_widget.scene.clear_geometry()

    # Add the spinal meshes to the scene.
    for name, mesh in zip(bodies, meshes):
        material = rendering.MaterialRecord()
        material.shader = "defaultLit"
        scene_widget.scene.add_geometry(name, mesh, material)

    # Create the global reference coordinate system.
    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2 * factor, origin=[0, 0, 0])

    axis_material = rendering.MaterialRecord()
    axis_material.shader = "defaultUnlit"

    scene_widget.scene.add_geometry("axis", axis, axis_material)
    scene_widget.scene.set_background([0.1, 0.1, 0.2, 1.0])

    # Calculate the scene boundaries.
    all_geometries = meshes + [axis]

    all_vertices = np.vstack([np.asarray(geometry.vertices) for geometry in all_geometries])

    bounds = o3d.geometry.AxisAlignedBoundingBox(all_vertices.min(axis=0), all_vertices.max(axis=0))

    center = bounds.get_center()

    # Configure the camera.
    scene_widget.setup_camera(60.0, bounds, center)

    scene_widget.scene.camera.look_at(
        center, center + [factor, 0, 0.6 * factor], [0, 0, 1])