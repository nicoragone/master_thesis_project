import numpy as np
from TC_model_generator.transformations import rotation_matrix, homogeneous_transformation_matrix


def test_rotation_matrix_identity() -> None:
    """Test that zero angles produce the identity rotation matrix."""
    rotation = rotation_matrix(0.0, 0.0, 0.0)
    assert np.allclose(rotation, np.eye(3))


def test_homogeneous_transformation_matrix() -> None:
    """Test the rotation and translation components of a transformation."""
    position = np.array([1.0, 2.0, 3.0])
    transformation = homogeneous_transformation_matrix(
        0.0, 0.0, 0.0, position
    )
    assert transformation.shape == (4, 4)
    assert np.allclose(transformation[:3, :3], np.eye(3))
    assert np.allclose(transformation[:3, 3], position)
    assert np.allclose(transformation[3, :], [0.0, 0.0, 0.0, 1.0])