import argparse
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from src.dem_loader import load_dem_75km, build_calc_grid
from src.road_design import build_road_corridor
from src.broad_phase import broad_phase_large_scale
from src.narrow_phase import narrow_phase_clip_integrate
from src.visualizer import generate_html_demo


def fit_road_profile(gx, gy, gZ, x_start, x_end, y_center, curve_amp, z_offset):
    interp = RegularGridInterpolator((gy, gx), gZ, method="linear")
    s = np.linspace(x_start, x_end, 200)
    cy = y_center + curve_amp * np.sin(2.0 * np.pi * (s - x_start) / (x_end - x_start))
    z_line = interp(np.column_stack([cy, s]))
    slope, intercept = np.polyfit(s - x_start, z_line, 1)
    return float(intercept + z_offset), float(slope)


def main():
    parser = argparse.ArgumentParser(description="75km x 75km 大尺度地形三维几何挖填方 Demo")
    parser.add_argument("--dem", type=str, default="data/colorado_75km_10m.tif")
    parser.add_argument("--grid-cells", type=int, default=2625, help="75000 / 2625 = 28.57m")
    parser.add_argument("--road-len", type=float, default=2000.0, help="走廊长度 (m)")
    parser.add_argument("--road-width", type=float, default=80.0, help="走廊宽度 (m)，2000*80=160000 m²")
    parser.add_argument("--z-offset", type=float, default=-12.0, help="相对拟合中心线的高程偏移 (m)")
    parser.add_argument("--out", type=str, default="output/terrain_3d_demo.html")
    args = parser.parse_args()

    raw_Z, src_res, (ext_x, ext_y) = load_dem_75km(args.dem)
    gx, gy, gZ, cell_size, total_tris = build_calc_grid(raw_Z, ext_x, ext_y, grid_cells=args.grid_cells)

    # 在 75km 地形中选取起伏明显、穿山脊跨山谷的 2000m x 80m 走廊
    x_start = ext_x * 0.5 - args.road_len * 0.5
    x_end = ext_x * 0.5 + args.road_len * 0.5
    y_center = ext_y * 0.5
    curve_amp = 160.0

    z0, long_slope = fit_road_profile(gx, gy, gZ, x_start, x_end, y_center, curve_amp, args.z_offset)
    rX, rY, rZ, r_verts, r_tris, boundary = build_road_corridor(
        x_start=x_start, x_end=x_end, y_center=y_center,
        width=args.road_width, curve_amp=curve_amp,
        z0=z0, long_slope=long_slope, cross_slope=0.02,
        n_len=80, n_wid=4,
    )

    t_verts, t_tris, pairs, gpu_time, backend = broad_phase_large_scale(gx, gy, gZ, r_verts, r_tris)
    stats = narrow_phase_clip_integrate(t_verts, t_tris, r_verts, r_tris, pairs)

    print(f"地形尺度    : {ext_x/1000:.1f} km x {ext_y/1000:.1f} km | 源 DEM {src_res[0]:.2f} x {src_res[1]:.2f} m")
    print(f"全图计算网  : 边长 {cell_size:.2f} m | 全图三角形 {total_tris:,}")
    print(f"道路设计面  : 长 {args.road_len:.0f}m x 宽 {args.road_width:.0f}m | z0={z0:.1f}m, 纵坡={long_slope*100:.2f}%")
    print(f"宽相筛选    : {backend} | 候选对 {len(pairs):,} | 耗时 {gpu_time:.4f} s")
    print(f"精确裁剪    : 求交三角形 {stats['intersecting_tris']:,} | 耗时 {stats['cpu_time']:.4f} s")
    print(f"走廊交叠面积: {stats['overlap_area']:,.1f} m² (挖方面积 {stats['cut_area']:,.1f} m², 填方面积 {stats['fill_area']:,.1f} m²)")
    print(f"挖方体积    : {stats['cut_vol']:,.1f} m³ | 填方体积: {stats['fill_vol']:,.1f} m³")

    road_params = dict(
        x_start=x_start, x_end=x_end, y_center=y_center,
        width=args.road_width, curve_amp=curve_amp,
        z0=z0, long_slope=long_slope, cross_slope=0.02,
    )
    generate_html_demo(
        args.out, raw_Z, src_res, rX, rY, rZ, boundary, road_params,
        stats, cell_size, total_tris, gpu_time, backend, pad_m=450.0,
    )
    print(f"[OK] 新版高精细 Demo 已生成: {args.out}")


if __name__ == "__main__":
    main()
