import numpy as np

from Dataset_processing.Compute_yaml_parameters import compute_volume_bounds


def test_compute_volume_bounds(tmp_path) -> None:
    """Check global volume bounds using synthetic point clouds."""

    model_folder = tmp_path / "4DMatch" / "Model14"
    model_folder.mkdir(parents=True)

    src_points = np.array([
        [0.0, 0.0, 0.0],
        [5.0, 10.0, 15.0],
    ])

    tgt_points = np.array([
        [10.0, 20.0, 30.0],
        [5.0, 10.0, 15.0],
    ])

    # Create the 30 files expected for the 4DMatch split.
    for i in range(30):
        np.savez(
            model_folder / f"low{i}.npz",
            s_pc=src_points,
            t_pc=tgt_points,
        )

    bounds = compute_volume_bounds(
        tmp_path,
        models=["14"],
        splits=["4DMatch"],
        labels=["low"],
    )

    expected_bounds = [
        [-1.0, -2.0, -3.0],
        [11.0, 22.0, 33.0],
    ]

    assert np.allclose(bounds, expected_bounds)