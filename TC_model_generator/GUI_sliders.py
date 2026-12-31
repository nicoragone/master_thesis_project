import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
import numpy as np
from pathlib import Path
from TC_model_generator.transformations import rotation_matrix, homogeneous_transformation_matrix
from TC_model_generator.model_config import (
    SCALE,
    ROTATION_WEIGHTS_FE,
    ROTATION_WEIGHTS_LB,
    ROTATION_WEIGHTS_AR,
    JOINTS,
    JOINT_LOCATIONS,
    JOINT_ORIENTATIONS,
)
from TC_model_generator.mesh_operations import update_meshes
from TC_model_generator.scene_operations import setup_scene
from TC_model_generator.mesh_io import save_meshes


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FOLDER = BASE_DIR / "Dataset" / "Base_meshes" / "Model27"
OUTPUT_BASE = BASE_DIR

# angles initialization for the first view
angle_total_deg_fe = 0
angle_total_deg_lb = 0
angle_total_deg_ar = 0

# translations initialization
posX = 0.0
posY = 0.0
posZ = 0.0

# global angles initialization
alpha = 0
beta = 0
gamma = 0

def apply_current_transformations() -> None:
    """
    Apply the current rotations and translations to all meshes.
    """
    update_meshes(
        meshes,
        bodies,
        original_vertices,
        (angle_total_deg_fe, angle_total_deg_lb, angle_total_deg_ar),
        (alpha, beta, gamma),
        (posX, posY, posZ)
    )


# Callback sliders:

# Flex-extension
def on_fe_changed(value):
    global angle_total_deg_fe
    angle_total_deg_fe = int(value)
    print("Flex-extension angle: " + str(int(value)) + "°")
    apply_current_transformations()

# Lateral bending
def on_lb_changed(value):
    global angle_total_deg_lb
    angle_total_deg_lb = int(value)
    print("Lateral bending angle: " + str(int(value)) + "°")
    apply_current_transformations()

# Axial rotation
def on_ar_changed(value):
    global angle_total_deg_ar
    angle_total_deg_ar = int(value)
    print("Axial rotation angle: " + str(int(value)) + "°")
    apply_current_transformations()

# Translation along X
def on_X_changed(value):
    global posX
    posX = value
    print("Translation along X: " + str(round(value, 3)) + " m")
    apply_current_transformations()

# Translation along Y
def on_Y_changed(value):
    global posY
    posY = value
    print("Translation along Y: " + str(round(value, 3)) + " m")
    apply_current_transformations()

# Translation along Z
def on_Z_changed(value):
    global posZ
    posZ = value
    print("Translation along Z: " + str(round(value, 3)) + " m")
    apply_current_transformations()

# Global rotation around X
def on_alpha_changed(value):
    global alpha
    alpha = int(value)
    print("Global rotation around X: " + str(int(value)) + "°")
    apply_current_transformations()

# Global rotation around Y
def on_beta_changed(value):
    global beta
    beta = int(value)
    print("Global rotation around Y: " + str(int(value)) + "°")
    apply_current_transformations()

# Global rotation around Z
def on_gamma_changed(value):
    global gamma
    gamma = int(value)
    print("Global rotation around Z: " + str(int(value)) + "°")
    apply_current_transformations()

# Reset view and basic Pose
def on_reset_clicked():
    global fe_slider, lb_slider, ar_slider, rX_slider, rY_slider, rZ_slider, tX_slider, tY_slider, tZ_slider
    global angle_total_deg_fe, angle_total_deg_lb, angle_total_deg_ar, alpha, beta, gamma, posX, posY, posZ
    global meshes
    for i, mesh in enumerate(meshes):
        mesh.vertices = o3d.utility.Vector3dVector(original_vertices[i].copy())
        mesh.compute_vertex_normals()
        mesh.compute_triangle_normals()
    fe_slider.int_value = 0
    lb_slider.int_value = 0
    ar_slider.int_value = 0
    rX_slider.int_value = 0
    rY_slider.int_value = 0
    rZ_slider.int_value = 0
    tX_slider.int_value = 0
    tY_slider.int_value = 0
    tZ_slider.int_value = 0
    angle_total_deg_fe = 0
    angle_total_deg_lb = 0
    angle_total_deg_ar = 0
    alpha = 0
    beta = 0
    gamma = 0
    posX = 0.0
    posY = 0.0
    posZ = 0.0
    setup_scene(scene, meshes, bodies, SCALE)

# Save meshes
def on_save():
    output_folder = input("Insert the name of the output folder: ")
    output_path = OUTPUT_BASE / output_folder
    saved_file = save_meshes(meshes, bodies, output_path)
    print(f"Mesh saved to: {saved_file}")

# Manual Layout: full screen scene, right floating panel
def on_layout(layout_context):
    r = window.content_rect
    scene.frame = r
    # panel on the top right
    pref = panel.calc_preferred_size(layout_context, gui.Widget.Constraints())
    margin = 10
    panel.frame = gui.Rect(r.get_right() - pref.width - margin, r.y + margin, pref.width, pref.height)

# Manage mouse clicks
def on_mouse_event(event):
    return gui.SceneWidget.EventCallbackResult.IGNORED


def main() -> None:
    """
    Initialize and run the spine visualization application.
    """
    global bodies, meshes, original_vertices
    global app_window, window, scene, panel
    global fe_slider, lb_slider, ar_slider
    global tX_slider, tY_slider, tZ_slider
    global rX_slider, rY_slider, rZ_slider
    global reset_btn, save_btn
    # First mesh loading
    bodies = list(ROTATION_WEIGHTS_FE.keys())
    meshes = []
    for name in bodies:
        mesh_path = INPUT_FOLDER / f"{name}.ply"
        mesh = o3d.io.read_triangle_mesh(mesh_path)
        mesh.compute_vertex_normals()
        mesh.compute_triangle_normals()
        meshes.append(mesh)

    # Get original vertices (for mesh updating)
    original_vertices = [np.asarray(mesh.vertices).copy() for mesh in meshes]

    # Create an empty GUI
    app = gui.Application.instance
    app.initialize()

    # Create a window
    window = app.create_window("Spine Viewer", 1200, 900)

    # SceneWidget
    scene = gui.SceneWidget()
    scene.scene = rendering.Open3DScene(window.renderer)
    window.add_child(scene)

    # Floating panel
    panel = gui.Vert()
    # Sliders
    panel.add_child(gui.Label("Flex-Extension [°]"))
    fe_slider = gui.Slider(gui.Slider.INT)
    fe_slider.set_limits(-70, 20)
    fe_slider.int_value = 0
    panel.add_child(fe_slider)
    panel.add_child(gui.Label(""))  # Empty space between two consecutive sliders
    panel.add_child(gui.Label("Lateral Bending [°]"))
    lb_slider = gui.Slider(gui.Slider.INT)
    lb_slider.set_limits(-25, 25)
    lb_slider.int_value = 0
    panel.add_child(lb_slider)
    panel.add_child(gui.Label(""))
    panel.add_child(gui.Label("Axial Rotation [°]"))
    ar_slider = gui.Slider(gui.Slider.INT)
    ar_slider.set_limits(-45, 45)
    ar_slider.int_value = 0
    panel.add_child(ar_slider)
    panel.add_child(gui.Label(""))
    panel.add_child(gui.Label("Translation X [m]"))
    tX_slider = gui.Slider(gui.Slider.DOUBLE)
    tX_slider.set_limits(-1, 1)
    tX_slider.int_value = 0
    panel.add_child(tX_slider)
    panel.add_child(gui.Label(""))
    panel.add_child(gui.Label("Translation Y [m]"))
    tY_slider = gui.Slider(gui.Slider.DOUBLE)
    tY_slider.set_limits(-1, 1)
    tY_slider.int_value = 0
    panel.add_child(tY_slider)
    panel.add_child(gui.Label(""))
    panel.add_child(gui.Label("Translation Z [m]"))
    tZ_slider = gui.Slider(gui.Slider.DOUBLE)
    tZ_slider.set_limits(-1, 1)
    tZ_slider.int_value = 0
    panel.add_child(tZ_slider)
    panel.add_child(gui.Label(""))
    panel.add_child(gui.Label("Angle X [°]"))
    rX_slider = gui.Slider(gui.Slider.INT)
    rX_slider.set_limits(-180, 180)
    rX_slider.int_value = 0
    panel.add_child(rX_slider)
    panel.add_child(gui.Label(""))
    panel.add_child(gui.Label("Angle Y [°]"))
    rY_slider = gui.Slider(gui.Slider.INT)
    rY_slider.set_limits(-180, 180)
    rY_slider.int_value = 0
    panel.add_child(rY_slider)
    panel.add_child(gui.Label(""))
    panel.add_child(gui.Label("Angle Z [°]"))
    rZ_slider = gui.Slider(gui.Slider.INT)
    rZ_slider.set_limits(-180, 180)
    rZ_slider.int_value = 0
    panel.add_child(rZ_slider)
    panel.add_child(gui.Label(""))
    reset_btn = gui.Button("Reset View")
    panel.add_child(reset_btn)
    panel.add_child(gui.Label(""))
    save_btn = gui.Button("Save Mesh")
    panel.add_child(save_btn)
    # Add panel to window
    window.add_child(panel)

    # Regulate scene
    setup_scene(scene, meshes, bodies, SCALE)

    # Associate slider to its relative callback
    fe_slider.set_on_value_changed(on_fe_changed)
    lb_slider.set_on_value_changed(on_lb_changed)
    ar_slider.set_on_value_changed(on_ar_changed)
    tX_slider.set_on_value_changed(on_X_changed)
    tY_slider.set_on_value_changed(on_Y_changed)
    tZ_slider.set_on_value_changed(on_Z_changed)
    rX_slider.set_on_value_changed(on_alpha_changed)
    rY_slider.set_on_value_changed(on_beta_changed)
    rZ_slider.set_on_value_changed(on_gamma_changed)

    # Associate button to its relative callback
    reset_btn.set_on_clicked(on_reset_clicked)
    save_btn.set_on_clicked(on_save)

    # Set window layout
    window.set_on_layout(on_layout)

    # Set mouse events
    scene.set_on_mouse(on_mouse_event)

    # Run GUI
    app.run()


if __name__ == "__main__":
    main()