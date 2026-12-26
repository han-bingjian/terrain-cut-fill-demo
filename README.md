# 大尺度地形三维几何与道路挖填方计算 Demo

基于真实 USGS 10m DEM 实现道路三维设计面建模、GPU/CPU 异构两阶段三角网求交（AMD HIP 宽相筛选 + CPU 精确裁剪与高差积分）及交互式 3D/2D 可视化。

## 快速运行
```bash
pip install -r requirements.txt
# 可选：在 AMD ROCm (R9700 / gfx1201) 环境编译原生 HIP 宽相内核
hipcc -O3 -shared -fPIC --offload-arch=gfx1201 src/broad_phase.hip -o src/libbroad_phase.so
# 生成交互式 HTML Demo
python3 run_demo.py --dem data/colorado_dem_10m.tif --out output/terrain_3d_demo.html
cd ~/terrain-cut-fill-demo

python3 - <<'EOF'
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

src_path = "data/usgs_10m_raw.tif"
dst_path = "data/colorado_75km_10m.tif"

with rasterio.open(src_path) as src:
    dst_crs = "EPSG:32613"  # UTM Zone 13N (单位：米)
    transform, width, height = calculate_default_transform(
        src.crs, dst_crs, src.width, src.height, *src.bounds, resolution=(10.0, 10.0)
    )
    utm_dem = np.empty((height, width), dtype=np.float32)
    reproject(
        source=rasterio.band(src, 1),
        destination=utm_dem,
        src_transform=src.transform,
        src_crs=src.crs,
        dst_transform=transform,
        dst_crs=dst_crs,
        resampling=Resampling.bilinear,
    )

# 精确裁切中心 7501 x 7501 像素（严格 75,000 m x 75,000 m，分辨率 10.00 x 10.00 m）
n = 7501
cy, cx = utm_dem.shape[0] // 2, utm_dem.shape[1] // 2
half = n // 2
crop = utm_dem[cy - half : cy - half + n, cx - half : cx - half + n]
crop_win = rasterio.windows.Window(cx - half, cy - half, n, n)
crop_transform = rasterio.windows.transform(crop_win, transform)

profile = {
    "driver": "GTiff",
    "dtype": "float32",
    "width": n,
    "height": n,
    "count": 1,
    "crs": dst_crs,
    "transform": crop_transform,
    "tiled": True,
    "compress": "deflate",
}
with rasterio.open(dst_path, "w", **profile) as dst:
    dst.write(crop, 1)

print(f"[OK] 75km x 75km 米制 10m DEM 已生成: {dst_path}")
print(f"     尺寸: {crop.shape[1]} x {crop.shape[0]} | 覆盖: {(n-1)*10/1000:.1f} km x {(n-1)*10/1000:.1f} km")
print(f"     高程范围: {np.nanmin(crop):.1f} m ~ {np.nanmax(crop):.1f} m")
