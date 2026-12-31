import copy
from pathlib import Path
import numpy as np
import open3d as o3d
from TC_model_generator.model_config import (
    ROTATION_WEIGHTS_FE,
    ROTATION_WEIGHTS_LB,
    ROTATION_WEIGHTS_AR,
    JOINTS,
    JOINT_LOCATIONS,
    JOINT_ORIENTATIONS,
)
from TC_model_generator.transformations import homogeneous_transformation_matrix


BASE_DIR = Path(__file__).resolve().parent.parent


LABELS = ["low", "medium", "high"]
SCALE = 680
N_CONFIGS = 30

WEIGHTS_FE = ROTATION_WEIGHTS_FE
WEIGHTS_LB = ROTATION_WEIGHTS_LB
WEIGHTS_AR = ROTATION_WEIGHTS_AR

BODIES = list(WEIGHTS_FE.keys())

LOCATION = JOINT_LOCATIONS
ORIENTATION = JOINT_ORIENTATIONS

INFO_FOLDER = (
    BASE_DIR
    / "Dataset"
    / "Clouds_for_lepard"
    / "Model27"
)


# Pose generator
def generate_pose(
    src_buffer_start: list[o3d.geometry.PointCloud],
    bodies: list[str],
    scale: float,
    config: str,
    info_folder: Path,
) -> o3d.geometry.PointCloud:
    """Generate a deformed point cloud from the vertebral point clouds."""

    filename = info_folder / f"{config}_Info.txt"

    with open(filename, "r") as f:
        lines = [next(f).strip() for _ in range(3)]

    angle_total_deg_fe = int(lines[0].split("= ")[1])
    angle_total_deg_lb = int(lines[1].split("= ")[1])
    angle_total_deg_ar = int(lines[2].split("= ")[1])

    transformed_pc = o3d.geometry.PointCloud()
    T_acc_global = np.eye(4)

    for pc, name in zip(src_buffer_start, bodies):
        new_pc = copy.deepcopy(pc)

        # Rotation weights
        weight_fe = WEIGHTS_FE[name]
        weight_lb = WEIGHTS_LB[name]
        weight_ar = WEIGHTS_AR[name]

        # Joint and mesh transformation
        center = pc.get_center()
        T_mesh = homogeneous_transformation_matrix(0, 0, 0, center)

        joint = JOINTS[name]
        T_joint_body = homogeneous_transformation_matrix(
            *ORIENTATION[joint],
            scale * np.asarray(LOCATION[joint]),
        )

        # Joint absolute pose
        T_joint = T_mesh @ T_joint_body

        # Local rotations
        angle_rad_fe = np.radians(weight_fe * angle_total_deg_fe)
        angle_rad_lb = np.radians(weight_lb * angle_total_deg_lb)
        angle_rad_ar = np.radians(weight_ar * angle_total_deg_ar)

        # Global rotations and translations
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
        T_acc_global = T_acc_global @ T_local

        # Apply transformation
        new_pc.transform(T_acc_global)
        new_pc.estimate_normals()
        transformed_pc += new_pc

    return transformed_pc


def main() -> None:
    """Generate high-resolution deformed point clouds."""

    folder_src = (
    BASE_DIR
    / "Dataset"
    / "Base_meshes"
    / "Model27")

    output_folder = (
    BASE_DIR
    / "Dataset"
    / "Clouds_for_lepard_high_res"
    / "Model27")

    output_folder.mkdir(parents=True, exist_ok=True)

    T_align = np.array([
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [1, 0, 0, 0],
        [0, 0, 0, 1],
    ])

    # Loading base configuration
    src_buffer_start = []

    for name in BODIES:
        filename_src = folder_src / f"{name}.ply"

        pc = o3d.io.read_point_cloud(str(filename_src))
        pc.transform(T_align)
        pc.estimate_normals()

        src_buffer_start.append(pc)

    # Generate deformed configurations
    for label in LABELS:
        for i in range(N_CONFIGS):
            config = label + str(i)

            tgt_pc = generate_pose(
                src_buffer_start,
                BODIES,
                SCALE,
                config,
                INFO_FOLDER,
            )

            filename_tgt_out = output_folder / f"{config}.ply"

            o3d.io.write_point_cloud(
                str(filename_tgt_out),
                tgt_pc,
            )


if __name__ == "__main__":
    main()