import numpy as np


def build_road_corridor(
    x_start=0.0,
    x_end=2000.0,
    y_center=1000.0,
    width=80.0,
    curve_amp=140.0,
    z0=2850.0,
    long_slope=0.02,
    cross_slope=0.02,
    n_len=60,
    n_wid=4,
):
    """
    构建三维道路设计面：
    - 平面采用沿 X 方向剪切的正弦平曲线，面积严格等于 (x_end - x_start) * width = 160,000 m²
    - 高程采用纵坡 (long_slope) + 双向路拱横坡 (cross_slope) 定义
    """
    s_vals = np.linspace(x_start, x_end, n_len + 1)
    t_vals = np.linspace(-width / 2.0, width / 2.0, n_wid + 1)
    S, T = np.meshgrid(s_vals, t_vals)

    center_y = y_center + curve_amp * np.sin(2.0 * np.pi * (S - x_start) / (x_end - x_start))
    X = S
    Y = center_y + T
    Z = z0 + long_slope * (S - x_start) - cross_slope * np.abs(T)

    verts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    ny, nx = X.shape
    tris = np.empty(((ny - 1) * (nx - 1) * 2, 3), dtype=np.int32)
    k = 0
    for r in range(ny - 1):
        for c in range(nx - 1):
            v00 = r * nx + c
            v01 = v00 + 1
            v10 = (r + 1) * nx + c
            v11 = v10 + 1
            tris[k] = (v00, v01, v11)
            tris[k + 1] = (v00, v11, v10)
            k += 2

    # 走廊边界闭合折线（用于黄色线可视化）
    top_edge = np.column_stack([X[-1, :], Y[-1, :], Z[-1, :]])
    bot_edge = np.column_stack([X[0, ::-1], Y[0, ::-1], Z[0, ::-1]])
    boundary = np.vstack([top_edge, bot_edge, top_edge[0:1]])
    return X, Y, Z, verts, tris, boundary
