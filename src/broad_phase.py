import time
import numpy as np


def _extract_submesh_from_cells(gx, gy, gZ, r_idx, c_idx):
    """将筛选出的网格单元 (r, c) 向量化转换为局部三角网 (verts, tris)。"""
    r0, r1 = int(r_idx.min()), int(r_idx.max()) + 1
    c0, c1 = int(c_idx.min()), int(c_idx.max()) + 1
    sub_x = gx[c0 : c1 + 1]
    sub_y = gy[r0 : r1 + 1]
    sub_Z = gZ[r0 : r1 + 1, c0 : c1 + 1]

    GX, GY = np.meshgrid(sub_x, sub_y)
    verts = np.column_stack([GX.ravel(), GY.ravel(), sub_Z.ravel()]).astype(np.float64)

    nx = len(sub_x)
    lr = r_idx - r0
    lc = c_idx - c0
    v00 = lr * nx + lc
    v01 = v00 + 1
    v10 = v00 + nx
    v11 = v10 + 1

    tris = np.empty((len(lr) * 2, 3), dtype=np.int32)
    tris[0::2, 0] = v00; tris[0::2, 1] = v01; tris[0::2, 2] = v11
    tris[1::2, 0] = v00; tris[1::2, 1] = v11; tris[1::2, 2] = v10
    return verts, tris


def broad_phase_large_scale(gx, gy, gZ, r_verts, r_tris):
    """
    面向 75km x 75km（1,378 万三角形）大尺度地形的宽相筛选：
    1) 对全图计算网格执行走廊全局 AABB 快速剔除
    2) 对候选地形三角形与道路设计面三角形执行精确 2D AABB 配对
    """
    t0 = time.perf_counter()

    r_xy = r_verts[r_tris, :2]
    r_min = r_xy.min(axis=1)
    r_max = r_xy.max(axis=1)
    r_boxes = np.hstack([r_min, r_max]).astype(np.float32)

    g_xmin, g_ymin = float(r_min[:, 0].min()), float(r_min[:, 1].min())
    g_xmax, g_ymax = float(r_max[:, 0].max()), float(r_max[:, 1].max())

    # 1) 全图 2625x2625 网格单元格宽相剔除
    c_mask = (gx[:-1] <= g_xmax) & (gx[1:] >= g_xmin)
    r_mask = (gy[:-1] <= g_ymax) & (gy[1:] >= g_ymin)
    c_ids = np.nonzero(c_mask)[0]
    r_ids = np.nonzero(r_mask)[0]

    RR, CC = np.meshgrid(r_ids, c_ids, indexing="ij")
    t_verts, t_tris = _extract_submesh_from_cells(gx, gy, gZ, RR.ravel(), CC.ravel())

    # 2) 地形候选三角形 vs 道路三角形 2D AABB 精确宽相配对
    t_xy = t_verts[t_tris, :2]
    t_boxes = np.hstack([t_xy.min(axis=1), t_xy.max(axis=1)]).astype(np.float32)

    ov = (
        (t_boxes[:, None, 0] <= r_boxes[None, :, 2])
        & (t_boxes[:, None, 2] >= r_boxes[None, :, 0])
        & (t_boxes[:, None, 1] <= r_boxes[None, :, 3])
        & (t_boxes[:, None, 3] >= r_boxes[None, :, 1])
    )
    pairs = np.argwhere(ov)
    elapsed = time.perf_counter() - t0
    return t_verts, t_tris, pairs, elapsed, "Vectorized Grid+AABB Broad-Phase"
