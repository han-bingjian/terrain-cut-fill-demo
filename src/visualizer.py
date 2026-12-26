import os
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio


def _wireframe_lines(X, Y, Z, step=1):
    lx, ly, lz = [], [], []
    ny, nx = X.shape
    for r in range(0, ny, step):
        lx.extend(X[r, :].tolist() + [None])
        ly.extend(Y[r, :].tolist() + [None])
        lz.extend(Z[r, :].tolist() + [None])
    for c in range(0, nx, step):
        lx.extend(X[:, c].tolist() + [None])
        ly.extend(Y[:, c].tolist() + [None])
        lz.extend(Z[:, c].tolist() + [None])
    return lx, ly, lz


def _extract_2d_tris(mesh):
    """从 3D 棱柱网格中提取每个子三角形的顶面 2D 闭合多边形，用于俯视图顶层矢量填充。"""
    px, py = [], []
    xs, ys = mesh["x"], mesh["y"]
    for base in range(0, len(xs), 6):
        px.extend([xs[base], xs[base + 1], xs[base + 2], xs[base], None])
        py.extend([ys[base], ys[base + 1], ys[base + 2], ys[base], None])
    return px, py


def generate_html_demo(
    out_path, raw_Z, src_res, rX, rY, rZ, boundary, road_params,
    stats, cell_size, total_tris, gpu_time, backend, pad_m=450.0
):
    rx_step, ry_step = src_res
    ny_raw, nx_raw = raw_Z.shape
    raw_x = np.arange(nx_raw, dtype=np.float64) * rx_step
    raw_y = np.arange(ny_raw, dtype=np.float64) * ry_step

    # 3D 窗口：正方形紧贴走廊
    cx_mid = 0.5 * (float(boundary[:, 0].min()) + float(boundary[:, 0].max()))
    cy_mid = 0.5 * (float(boundary[:, 1].min()) + float(boundary[:, 1].max()))
    span = max(
        float(boundary[:, 0].max() - boundary[:, 0].min()),
        float(boundary[:, 1].max() - boundary[:, 1].min()),
    ) + 2.0 * pad_m
    half = span * 0.5

    ix = np.where((raw_x >= cx_mid - half) & (raw_x <= cx_mid + half))[0]
    iy = np.where((raw_y >= cy_mid - half) & (raw_y <= cy_mid + half))[0]
    stride = max(1, max(len(ix), len(iy)) // 300)
    ix, iy = ix[::stride], iy[::stride]

    vx, vy = raw_x[ix], raw_y[iy]
    vZ = raw_Z[np.ix_(iy, ix)].astype(np.float64)
    VX, VY = np.meshgrid(vx, vy)

    # ==========================================
    # ① 三维地形与设计面
    # ==========================================
    fig3d = go.Figure()

    fig3d.add_trace(go.Surface(
        x=vx, y=vy, z=vZ, colorscale="Earth", name="地形高程",
        colorbar=dict(title="高程 (m)", len=0.72), opacity=0.92,
        lighting=dict(ambient=0.58, diffuse=0.78, specular=0.08, roughness=0.85),
        showscale=True,
    ))

    grid_step = max(1, int(round(cell_size / (vx[1] - vx[0]))))
    tx, ty, tz = _wireframe_lines(VX, VY, vZ + 0.6, step=grid_step)
    fig3d.add_trace(go.Scatter3d(
        x=tx, y=ty, z=tz, mode="lines", name="地形网格",
        line=dict(color="rgba(20,30,48,0.32)", width=1),
    ))

    fig3d.add_trace(go.Surface(
        x=rX, y=rY, z=rZ, name="道路三维设计面",
        colorscale=[[0, "#f59e0b"], [1, "#ea580c"]], showscale=False, opacity=0.90,
    ))

    rx, ry, rz = _wireframe_lines(rX, rY, rZ + 0.8, step=2)
    fig3d.add_trace(go.Scatter3d(
        x=rx, y=ry, z=rz, mode="lines", name="设计面网格",
        line=dict(color="#78350f", width=2),
    ))

    cm = stats["cut_mesh"]
    if cm["i"]:
        fig3d.add_trace(go.Mesh3d(
            x=cm["x"], y=cm["y"], z=cm["z"], i=cm["i"], j=cm["j"], k=cm["k"],
            color="#e63946", opacity=0.88, flatshading=True, name="挖方区",
        ))

    fm = stats["fill_mesh"]
    if fm["i"]:
        fig3d.add_trace(go.Mesh3d(
            x=fm["x"], y=fm["y"], z=fm["z"], i=fm["i"], j=fm["j"], k=fm["k"],
            color="#277da1", opacity=0.88, flatshading=True, name="填方区",
        ))

    fig3d.add_trace(go.Scatter3d(
        x=boundary[:, 0], y=boundary[:, 1], z=boundary[:, 2] + 1.8,
        mode="lines", name="道路走廊边界", line=dict(color="#facc15", width=5),
    ))

    fig3d.update_layout(
        height=820, margin=dict(l=0, r=0, t=24, b=0),
        scene=dict(
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="高程 Z (m)",
            aspectmode="manual", aspectratio=dict(x=1.25, y=1.25, z=0.55),
            camera=dict(eye=dict(x=1.25, y=-1.35, z=0.90)),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )

    # ==========================================
    # ② 高清宽屏平面俯视图（矢量精确挖填三角面，完全置顶且无 NaN）
    # ==========================================
    x2_min = float(boundary[:, 0].min()) - 250.0
    x2_max = float(boundary[:, 0].max()) + 250.0
    y2_min = float(boundary[:, 1].min()) - 420.0
    y2_max = float(boundary[:, 1].max()) + 420.0

    ix2 = np.where((raw_x >= x2_min) & (raw_x <= x2_max))[0]
    iy2 = np.where((raw_y >= y2_min) & (raw_y <= y2_max))[0]
    vx2, vy2 = raw_x[ix2], raw_y[iy2]
    vZ2 = raw_Z[np.ix_(iy2, ix2)].astype(np.float64)

    fig2d = go.Figure()

    # 1) 柔和地形高程等高线底图（暖灰/米绿/棕，避免与蓝色填方撞色）
    topo_muted = [
        [0.00, "#e7efe8"],
        [0.35, "#dce6d5"],
        [0.65, "#e6dec8"],
        [0.85, "#d8c5a3"],
        [1.00, "#bfa482"],
    ]
    fig2d.add_trace(go.Contour(
        x=vx2, y=vy2, z=vZ2,
        colorscale=topo_muted,
        ncontours=30,
        contours=dict(
            coloring="heatmap",
            showlines=True,
            showlabels=True,
            labelfont=dict(size=10, color="#475569"),
        ),
        line=dict(color="rgba(71,85,105,0.40)", width=0.8),
        colorbar=dict(title="地形高程 (m)", len=0.92),
        hovertemplate="X: %{x:.1f} m<br>Y: %{y:.1f} m<br>地形高程: %{z:.1f} m<extra>地形</extra>",
        name="地形等高线",
    ))

    # 2) 矢量挖方区（精确裁剪三角形，高饱和红色置顶）
    if cm["i"]:
        cut_x, cut_y = _extract_2d_tris(cm)
        fig2d.add_trace(go.Scatter(
            x=cut_x, y=cut_y, mode="lines", fill="toself",
            fillcolor="rgba(230, 57, 70, 0.85)",
            line=dict(color="rgba(185, 28, 28, 0.55)", width=0.5),
            name=f"挖方区（{stats['cut_area']:,.0f} m²）",
            hoverinfo="name",
        ))

    # 3) 矢量填方区（精确裁剪三角形，高饱和蓝色置顶）
    if fm["i"]:
        fill_x, fill_y = _extract_2d_tris(fm)
        fig2d.add_trace(go.Scatter(
            x=fill_x, y=fill_y, mode="lines", fill="toself",
            fillcolor="rgba(37, 99, 235, 0.85)",
            line=dict(color="rgba(29, 78, 216, 0.55)", width=0.5),
            name=f"填方区（{stats['fill_area']:,.0f} m²）",
            hoverinfo="name",
        ))

    # 4) 黄色走廊边界
    fig2d.add_trace(go.Scatter(
        x=boundary[:, 0], y=boundary[:, 1], mode="lines", name="道路走廊边界",
        line=dict(color="#eab308", width=3.0),
        hoverinfo="skip",
    ))

    # 5) 道路中心线与里程桩号
    x0, x1 = road_params["x_start"], road_params["x_end"]
    yc, amp = road_params["y_center"], road_params["curve_amp"]
    s_line = np.linspace(x0, x1, 120)
    y_line = yc + amp * np.sin(2.0 * np.pi * (s_line - x0) / (x1 - x0))
    fig2d.add_trace(go.Scatter(
        x=s_line, y=y_line, mode="lines", name="道路中心线",
        line=dict(color="#111827", width=1.6, dash="dash"),
        hoverinfo="skip",
    ))

    s_ticks = np.arange(0, (x1 - x0) + 1e-6, 500.0)
    sx_ticks = x0 + s_ticks
    sy_ticks = yc + amp * np.sin(2.0 * np.pi * s_ticks / (x1 - x0))
    labels = [f"K{int(d//1000)}+{int(d%1000):03d}" for d in s_ticks]
    fig2d.add_trace(go.Scatter(
        x=sx_ticks, y=sy_ticks, mode="markers+text", name="里程桩号",
        marker=dict(color="#111827", size=7, line=dict(color="#facc15", width=1.5)),
        text=labels, textposition="top center",
        textfont=dict(size=12, color="#111827"),
        hoverinfo="skip",
    ))

    fig2d.update_layout(
        height=640,
        margin=dict(l=60, r=30, t=35, b=55),
        xaxis=dict(title="X (m)", range=[x2_min, x2_max], constrain="domain"),
        yaxis=dict(title="Y (m)", range=[y2_min, y2_max], scaleanchor="x", scaleratio=1, constrain="domain"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        plot_bgcolor="white",
    )

    div3d = pio.to_html(fig3d, full_html=False, include_plotlyjs=True)
    div2d = pio.to_html(fig2d, full_html=False, include_plotlyjs=False)

    html = f"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>大尺度地形三维几何 Demo</title>
<style>
body {{ font-family: Arial, sans-serif; color:#172033; background:#f3f6fa; margin:22px; }}
.panel {{ background:white; border-radius:12px; padding:20px 24px; margin:14px 0;
          box-shadow:0 2px 10px rgba(20,40,70,.10); }}
.grid {{ display:grid; grid-template-columns:repeat(4,minmax(150px,1fr)); gap:12px; }}
.metric {{ background:#f1f5f9; border-radius:10px; padding:14px; }}
.label {{ color:#536174; font-size:13px; }}
.value {{ color:#132238; font-size:22px; font-weight:700; margin-top:6px; }}
.small {{ color:#536174; line-height:1.65; }}
</style>
</head>
<body>
<div class="panel">
<h1>大尺度地形三维几何 Demo（75 km × 75 km 全图计算）</h1>
<p class="small">
操作方式：鼠标拖动旋转三维视图；滚轮缩放；右键拖动平移。
点击图例名称可显示或隐藏地形网格、设计面、挖方和填方图层。
全图计算三角网规模：{total_tris:,} 个三角形（{backend}），三维与俯视图均以 10 m 原始精度展示走廊区域。
</p>
<div class="grid">
<div class="metric"><div class="label">源 DEM 分辨率</div><div class="value">{src_res[0]:.2f} × {src_res[1]:.2f} m</div></div>
<div class="metric"><div class="label">计算网格边长</div><div class="value">{cell_size:.2f} m</div></div>
<div class="metric"><div class="label">求交三角形</div><div class="value">{stats['intersecting_tris']:,}</div></div>
<div class="metric"><div class="label">走廊交叠面积</div><div class="value">{stats['overlap_area']:,.1f} m²</div></div>
<div class="metric"><div class="label">挖方体积</div><div class="value" style="color:#e63946">{stats['cut_vol']:,.1f} m³</div></div>
<div class="metric"><div class="label">填方体积</div><div class="value" style="color:#277da1">{stats['fill_vol']:,.1f} m³</div></div>
<div class="metric"><div class="label">宽相筛选时间</div><div class="value">{gpu_time:.4f} s</div></div>
<div class="metric"><div class="label">CPU 精确裁剪</div><div class="value">{stats['cpu_time']:.4f} s</div></div>
</div>
<h3>颜色是什么意思</h3>
<p class="small">
地形颜色：高程色带；深色线：地形网格；橙色面：道路三维设计面；
深棕线：设计面网格；红色立体块：挖方区；蓝色立体块：填方区；黄色线：道路走廊边界。
</p>
<h3>精度说明</h3>
<p class="small">
地形精度受源 DEM 的空间分辨率和高程基准限制。计算在当前 75 km × 75 km 三角网内进行，
道路设计面采用纵坡与横坡定义；挖填方按两曲面高差积分。
当前模型没有边坡、结构层、地层及测量误差，结果是算法 Demo，
不能直接作为工程结算量。
</p>
</div>

<div class="panel">
<h2>① 三维地形与设计面</h2>
{div3d}
</div>

<div class="panel">
<h2>② 平面俯视图（等高线与精确挖填区域）</h2>
{div2d}
</div>
</body>
</html>"""

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
