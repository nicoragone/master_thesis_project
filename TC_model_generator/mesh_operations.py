
"""
Operations for applying kinematic transformations to spinal meshes.
"""

import numpy as np
import open3d as o3d

from TC_model_generator.transformations import (
    homogeneous_transformation_matrix,
)
from TC_model_generator.model_config import (
    ROTATION_WEIGHTS_FE,
    ROTATION_WEIGHTS_LB,
    ROTATION_WEIGHTS_AR,
    JOINTS,
    JOINT_LOCATIONS,
    JOINT_ORIENTATIONS,
    SCALE,
)


def update_meshes(
    meshes: list[o3d.geometry.TriangleMesh],
    bodies: list[str],
    original_vertices: list[np.ndarray],
    angles: tuple[float, float, float],
    global_angles: tuple[float, float, float],
    positions: tuple[float, float, float],
) -> None:
    """
    Apply kinematic transformations to the spinal meshes.

    Args:
        meshes: List of Open3D meshes.
        bodies: Names associated with each mesh.
        original_vertices: Original vertex coordinates for each mesh.
        angles: Flexion-extension, lateral bending and axial rotation.
        global_angles: Global rotations around X, Y and Z axes.
        positions: Global translations along X, Y and Z axes.

    Returns:
        None.
    """
    angle_fe, angle_lb, angle_ar = angles
    alpha, beta, gamma = global_angles
    pos_x, pos_y, pos_z = positions

    accumulated_transform = np.eye(4)
    first = True

    for i, (mesh, name) in enumerate(zip(meshes, bodies)):
        vertices_orig = original_vertices[i]

        weight_fe = ROTATION_WEIGHTS_FE[name]
        weight_lb = ROTATION_WEIGHTS_LB[name]
        weight_ar = ROTATION_WEIGHTS_AR[name]

        center = np.mean(vertices_orig, axis=0)
        T_mesh = homogeneous_transformation_matrix(0, 0, 0, center)

        joint = JOINTS[name]
        T_joint_body = homogeneous_transformation_matrix(
            *JOINT_ORIENTATIONS[joint],
            SCALE * np.array(JOINT_LOCATIONS[joint]),
        )

        T_joint = T_mesh @ T_joint_body

        angle_rad_fe = np.radians(weight_fe * angle_fe)
        angle_rad_lb = np.radians(weight_lb * angle_lb)
        angle_rad_ar = np.radians(weight_ar * angle_ar)

        alpha_rad = np.radians(alpha)
        beta_rad = np.radians(beta)
        gamma_rad = np.radians(gamma)

        if first:
            T_rotation = homogeneous_transformation_matrix(
                angle_rad_lb + alpha_rad,
                angle_rad_ar + beta_rad,
                angle_rad_fe + gamma_rad,
                SCALE * np.array([pos_x, pos_y, pos_z]),
            )
            first = False
        else:
            T_rotation = homogeneous_transformation_matrix(
                angle_rad_lb,
                angle_rad_ar,
                angle_rad_fe,
                [0, 0, 0],
            )

        T_to_origin = np.eye(4)
        T_to_origin[:3, :3] = T_joint[:3, :3].T
        T_to_origin[:3, 3] = -T_joint[:3, :3].T @ T_joint[:3, 3]

        T_local = T_joint @ T_rotation @ T_to_origin
        accumulated_transform = accumulated_transform @ T_local

        vertices_h = np.hstack([
            vertices_orig,
            np.ones((vertices_orig.shape[0], 1)),
        ])

        vertices_transformed = (
            accumulated_transform @ vertices_h.T
        ).T[:, :3]

        mesh.vertices = o3d.utility.Vector3dVector(vertices_transformed)
        mesh.compute_vertex_normals()
        mesh.compute_triangle_normals()