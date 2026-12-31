import copy
import numpy as np
import open3d as o3d
from pathlib import Path
from TC_model_generator.transformations import (rotation_matrix, homogeneous_transformation_matrix)
from TC_model_generator.model_config import (
    ROTATION_WEIGHTS_FE,
    ROTATION_WEIGHTS_LB,
    ROTATION_WEIGHTS_AR,
    JOINTS,
    JOINT_LOCATIONS,
    JOINT_ORIENTATIONS,
)


BASE_DIR = Path(__file__).resolve().parent.parent

# series number containing vertebral meshes:
# series = ['14', '20', '21', '25', '27']
series = ['14', '20', '21', '25']
# scale conversion factor
# scales = [769, 763, 750, 642, 680]
scales = [769, 763, 750, 642]
# deformation classes
labels = ['low', 'medium', 'high']

weights_fe = ROTATION_WEIGHTS_FE
weights_lb = ROTATION_WEIGHTS_LB
weights_ar = ROTATION_WEIGHTS_AR

Joints = JOINTS
Location = JOINT_LOCATIONS
Orientation = JOINT_ORIENTATIONS


# Pose generator
def generate_pose(src_buffer_start, bodies, label, num_points, scale):
    transformed_pc = o3d.geometry.PointCloud()
    vector_field = np.zeros((num_points, 3))
    j = 0
    if label == "low":
        angle_total_deg_fe = np.random.randint(-23, 7)
        angle_total_deg_lb =np.random.randint(-8, 8)
        angle_total_deg_ar = np.random.randint(-15, 15)
    elif label == "medium":
        angle_total_deg_fe = np.random.choice(np.concatenate((np.arange(-46, -23), np.arange(7,14))))
        angle_total_deg_lb = np.random.choice([-1, 1]) * np.random.randint(8, 16)
        angle_total_deg_ar = np.random.choice([-1, 1]) * np.random.randint(15, 30)
    else:
        angle_total_deg_fe = np.random.choice(np.concatenate((np.arange(-70, -46), np.arange(14, 20))))
        angle_total_deg_lb = np.random.choice([-1, 1]) * np.random.randint(16, 25)
        angle_total_deg_ar = np.random.choice([-1, 1]) * np.random.randint(30, 45)
    T_acc_global = np.eye(4)
    for pc, name in zip(src_buffer_start, bodies):
        new_pc = copy.deepcopy(pc)
        # Rotation weights
        weight_fe = weights_fe[name]
        weight_lb = weights_lb[name]
        weight_ar = weights_ar[name]
        # Joint and mesh transformation
        center = pc.get_center()
        T_mesh = homogeneous_transformation_matrix(0, 0, 0, center)
        joint = Joints[name]
        T_joint_body = homogeneous_transformation_matrix(*Orientation[joint], scale * Location[joint])
        # Joint absolute pose
        T_joint = T_mesh @ T_joint_body
        # Local rotations
        angle_rad_fe = np.radians(weight_fe * angle_total_deg_fe)
        angle_rad_lb = np.radians(weight_lb * angle_total_deg_lb)
        angle_rad_ar = np.radians(weight_ar * angle_total_deg_ar)
        # Global rotations and translations
        T_rotation = homogeneous_transformation_matrix(angle_rad_lb, angle_rad_ar, angle_rad_fe,
                                                       [0, 0, 0])
        T_to_origin = np.eye(4)
        T_to_origin[:3, :3] = T_joint[:3, :3].T
        T_to_origin[:3, 3] = -T_joint[:3, :3].T @ T_joint[:3, 3]
        T_local = T_joint @ T_rotation @ T_to_origin
        T_acc_global = T_acc_global @ T_local
        # Apply transformation
        new_pc.transform(T_acc_global)
        new_pc.estimate_normals()
        flow = np.zeros((np.asarray(new_pc.points).shape[0], 3))
        for i in range(flow.shape[0]):
            flow[i, :] = np.asarray(new_pc.points)[i, :] - np.asarray(pc.points)[i, :]
        vector_field[j : j + (np.asarray(new_pc.points)).shape[0], :] = flow
        j += (np.asarray(new_pc.points)).shape[0]
        transformed_pc += new_pc
    return transformed_pc, angle_total_deg_fe, angle_total_deg_lb, angle_total_deg_ar, vector_field

def downsample_point_cloud(pcd, voxel_size):
    pcd_down = pcd.voxel_down_sample(voxel_size)
    return pcd_down



def main() -> None:
    """Generate deformed configurations for the selected models."""

    # Main cicle
    for serie, scale in zip(series, scales):
        folder_src = BASE_DIR / "Dataset" / "Base_meshes" / f"Model{serie}"
        bodies = list(weights_fe.keys())
        src_buffer_start = []
        T_align = np.array([[0, 1, 0, 0],
                            [0, 0, 1, 0],
                            [1, 0, 0, 0],
                            [0, 0, 0, 1]])

        # Loading base configuration
        num_points = 0
        SRC_pc = o3d.geometry.PointCloud()
        for name in bodies:
            filename_src = folder_src / f"{name}.ply"
            # Starting point clouds (unique point cloud) and meshes
            pc = o3d.io.read_point_cloud(str(filename_src))
            pc.transform(T_align)
            pc.estimate_normals()
            # Downsample source point cloud, in a way to have a max point number 10000
            voxel_size = scale * 0.005
            pc_down = downsample_point_cloud(pc, voxel_size)
            num_points += np.asarray(pc_down.points).shape[0]
            src_buffer_start.append(pc_down)
            SRC_pc += pc_down
        output_folder = BASE_DIR / "Dataset" / "Clouds_for_lepard" / f"Model{serie}"
        output_folder.mkdir(parents=True, exist_ok=True)
        # Save source point cloud
        filename_src_out = output_folder + "//base.ply"
        o3d.io.write_point_cloud(filename_src_out, SRC_pc)

        # Generate deformed configuration
        for label in labels:
            num_configs = 600
            for i in range(num_configs):
                tgt_pc, theta_fe, theta_lb, theta_ar, vector_field = generate_pose(src_buffer_start, bodies, label,
                                                                                   num_points, scale)
                filename_tgt_out = output_folder / f"{label}{i}.ply"
                o3d.io.write_point_cloud(str(filename_tgt_out), tgt_pc)

                filename_info = output_folder / f"{label}{i}_Info.txt"

                with open(filename_info, "a") as f:
                    f.write("Theta_fe[°] = " + str(theta_fe) + "\n")
                    f.write("Theta_lb[°] = " + str(theta_lb) + "\n")
                    f.write("Theta_ar[°] = " + str(theta_ar) + "\n\n")
                    f.write("Vector filed [mm] :" + "\n")
                    for j in range(vector_field.shape[0]):
                        f.write(str(vector_field[j, 0]) + "\t")
                        f.write(str(vector_field[j, 1]) + "\t")
                        f.write(str(vector_field[j, 2]) + "\n")


if __name__ == "__main__":
    main()