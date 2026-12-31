import numpy as np


def rotation_matrix(angleX: float, angleY: float, angleZ: float,) -> np.ndarray:
    """Build a 3D rotation matrix from three angles in radians."""
    # Lateral bending
    c, s = np.cos(angleX), np.sin(angleX)
    Rx = np.array([
        [1, 0, 0],
        [0, c, -s],
        [0, s, c],
    ])

    # Axial rotation
    c, s = np.cos(angleY), np.sin(angleY)
    Ry = np.array([
        [c, 0, s],
        [0, 1, 0],
        [-s, 0, c],
    ])

    # Flexion-extension
    c, s = np.cos(angleZ), np.sin(angleZ)
    Rz = np.array([
        [c, -s, 0],
        [s, c, 0],
        [0, 0, 1],
    ])

    return Rx @ Ry @ Rz


def homogeneous_transformation_matrix(angleX: float, angleY: float, angleZ: float,
                                      position: np.ndarray | list[float],) -> np.ndarray:
    """Build a 4x4 homogeneous transformation matrix.

    Args:
        angleX: Rotation angle around X, in radians.
        angleY: Rotation angle around Y, in radians.
        angleZ: Rotation angle around Z, in radians.
        position: Translation vector with three coordinates.

    Returns:
        A 4x4 homogeneous transformation matrix.
    """
    transformation = np.eye(4)
    transformation[:3, :3] = rotation_matrix(angleX, angleY, angleZ)
    transformation[:3, 3] = position
    return transformation



def inverse_transform(T: np.ndarray) -> np.ndarray:
    """Compute the inverse of a homogeneous transformation matrix.

    Args:
        T: A 4x4 homogeneous transformation matrix.

    Returns:
        The inverse of the input transformation matrix.
    """

    T_inv = np.eye(4)
    T_inv[:3, :3] = T[:3, :3].T
    T_inv[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return T_inv