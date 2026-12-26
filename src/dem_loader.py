import os
import numpy as np
from scipy.ndimage import zoom
import rasterio


def load_dem_75km(tif_path="data/colorado_75km_10m.tif"):
    if not os.path.exists(tif_path):
        raise FileNotFoundError(f"找不到 DEM 文件: {tif_path}")
    with rasterio.open(tif_path) as src:
        Z = src.read(1).astype(np.float32)
        res_x, res_y = abs(src.res[0]), abs(src.res[1])
        if src.nodata is not None:
            mask = (Z == src.nodata) | ~np.isfinite(Z)
            if np.any(mask):
                Z[mask] = float(np.nanmedian(Z[~mask]))
        Z = np.flipud(Z)
        ny, nx = Z.shape
        extent_x = (nx - 1) * res_x
        extent_y = (ny - 1) * res_y
    return Z, (res_x, res_y), (extent_x, extent_y)


def build_calc_grid(Z, extent_x, extent_y, grid_cells=2625):
    """将 75km x 75km 10m DEM 重采样到 2625x2625 计算网格（边长 28.57m，共 13,781,250 个三角形）。"""
    target_n = grid_cells + 1
    scale_y = target_n / Z.shape[0]
    scale_x = target_n / Z.shape[1]
    gZ = zoom(Z, (scale_y, scale_x), order=1).astype(np.float32)
    gx = np.linspace(0.0, extent_x, gZ.shape[1], dtype=np.float64)
    gy = np.linspace(0.0, extent_y, gZ.shape[0], dtype=np.float64)
    cell_size = float(gx[1] - gx[0])
    total_tris = (gZ.shape[0] - 1) * (gZ.shape[1] - 1) * 2
    return gx, gy, gZ, cell_size, total_tris
