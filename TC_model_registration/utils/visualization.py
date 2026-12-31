from collections.abc import Sequence
import numpy as np
import open3d as o3d


def show_point_clouds(
    src: o3d.geometry.PointCloud | Sequence[o3d.geometry.PointCloud],
    tgt: o3d.geometry.PointCloud | Sequence[o3d.geometry.PointCloud],
    title: str,
    src_color: tuple[float, float, float] = (1, 0, 0),
    tgt_color: tuple[float, float, float] = (0, 0, 1),
    frame_size: float = 100.0,
    background_color: tuple[float, float, float] = (0, 0, 0),
    window_size: tuple[int, int] | None = None
) -> None:
    """
    Display source and target point clouds in an Open3D visualization window.

    Args:
        src: Source point cloud or sequence of source point clouds.
        tgt: Target point cloud or sequence of target point clouds.
        title: Title of the visualization window.
        src_color: RGB color assigned to source point clouds.
        tgt_color: RGB color assigned to target point clouds.
        frame_size: Size of the coordinate reference frame.
        background_color: RGB color of the visualization background.
        window_size: Optional window dimensions (width, height).
    """
    src_clouds = [src] if isinstance(src, o3d.geometry.PointCloud) else src
    tgt_clouds = [tgt] if isinstance(tgt, o3d.geometry.PointCloud) else tgt

    vis = o3d.visualization.Visualizer()

    if window_size is None:
        vis.create_window(window_name=title)
    else:
        vis.create_window(
            window_name=title,
            width=window_size[0],
            height=window_size[1]
        )

    for pc in src_clouds:
        pc.paint_uniform_color(src_color)
        vis.add_geometry(pc)

    for pc in tgt_clouds:
        pc.paint_uniform_color(tgt_color)
        vis.add_geometry(pc)

    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=frame_size,
        origin=[0, 0, 0]
    )
    vis.add_geometry(coordinate_frame)

    render_option = vis.get_render_option()
    render_option.background_color = np.asarray(background_color)

    vis.run()
    vis.destroy_window()
