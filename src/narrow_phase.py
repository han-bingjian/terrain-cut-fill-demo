import time
import numpy as np


def _clip_polygon_2d(subject_poly, clip_tri):
    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-9

    def intersect(p1, p2, a, b):
        dc = (a[0] - b[0], a[1] - b[1])
        dp = (p1[0] - p2[0], p1[1] - p2[1])
        denom = dc[0] * dp[1] - dc[1] * dp[0]
        if abs(denom) < 1e-12:
            return p2
        n1 = a[0] * b[1] - a[1] * b[0]
        n2 = p1[0] * p2[1] - p1[1] * p2[0]
        return ((n1 * dp[0] - n2 * dc[0]) / denom, (n1 * dp[1] - n2 * dc[1]) / denom)

    area2 = (
        (clip_tri[1][0] - clip_tri[0][0]) * (clip_tri[2][1] - clip_tri[0][1])
        - (clip_tri[1][1] - clip_tri[0][1]) * (clip_tri[2][0] - clip_tri[0][0])
    )
    if area2 < 0:
        clip_tri = [clip_tri[0], clip_tri[2], clip_tri[1]]

    output = list(subject_poly)
    for i in range(3):
        a, b = clip_tri[i], clip_tri[(i + 1) % 3]
        if not output:
            return []
        inp = output
        output = []
        s = inp[-1]
        for e in inp:
            if inside(e, a, b):
                if not inside(s, a, b):
                    output.append(intersect(s, e, a, b))
                output.append(e)
            elif inside(s, a, b):
                output.append(intersect(s, e, a, b))
            s = e
    return output


def _eval_plane_z(tri3d, xy):
    p0, p1, p2 = tri3d[0], tri3d[1], tri3d[2]
    v0x, v0y = p1[0] - p0[0], p1[1] - p0[1]
    v1x, v1y = p2[0] - p0[0], p2[1] - p0[1]
    v2x, v2y = xy[0] - p0[0], xy[1] - p0[1]
    denom = v0x * v1y - v1x * v0y
    if abs(denom) < 1e-12:
        return float(p0[2])
    u = (v2x * v1y - v1x * v2y) / denom
    v = (v0x * v2y - v2x * v0y) / denom
    w = 1.0 - u - v
    return float(w * p0[2] + u * p1[2] + v * p2[2])


def _append_prism(mesh, pts_xy, z_top, z_bot):
    """添加闭合 3D 三棱柱（顶面 + 底面 + 3 个侧壁），让挖填块立体清晰可见。"""
    base = len(mesh["x"])
    # 顶面 3 个点 (略抬 0.4m 防 Z-fighting)
    for (x, y), z in zip(pts_xy, z_top):
        mesh["x"].append(float(x))
        mesh["y"].append(float(y))
        mesh["z"].append(float(z) + 0.4)
    # 底面 3 个点
    for (x, y), z in zip(pts_xy, z_bot):
        mesh["x"].append(float(x))
        mesh["y"].append(float(y))
        mesh["z"].append(float(z))

    b = base
    # 顶面 & 底面
    faces = [
        (b + 0, b + 1, b + 2),
        (b + 3, b + 5, b + 4),
        # 3 个侧壁（每个侧壁 2 个三角形）
        (b + 0, b + 3, b + 4), (b + 0, b + 4, b + 1),
        (b + 1, b + 4, b + 5), (b + 1, b + 5, b + 2),
        (b + 2, b + 5, b + 3), (b + 2, b + 3, b + 0),
    ]
    for f0, f1, f2 in faces:
        mesh["i"].append(f0)
        mesh["j"].append(f1)
        mesh["k"].append(f2)


def _integrate_sub_tri(pts_xy, zt_vals, zr_vals, cut_mesh, fill_mesh):
    x0, y0 = pts_xy[0]
    x1, y1 = pts_xy[1]
    x2, y2 = pts_xy[2]
    area = 0.5 * abs((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0))
    if area < 1e-6:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    dz = [t - r for t, r in zip(zt_vals, zr_vals)]

    if dz[0] >= 0 and dz[1] >= 0 and dz[2] >= 0:
        vol = area * (dz[0] + dz[1] + dz[2]) / 3.0
        _append_prism(cut_mesh, pts_xy, zt_vals, zr_vals)
        return area, vol, 0.0, area, 0.0

    if dz[0] <= 0 and dz[1] <= 0 and dz[2] <= 0:
        vol = area * (-(dz[0] + dz[1] + dz[2])) / 3.0
        _append_prism(fill_mesh, pts_xy, zr_vals, zt_vals)
        return area, 0.0, vol, 0.0, area

    pos = [i for i, d in enumerate(dz) if d > 0]
    neg = [i for i, d in enumerate(dz) if d <= 0]
    i0 = pos[0] if len(pos) == 1 else neg[0]
    i1, i2 = (neg[0], neg[1]) if len(pos) == 1 else (pos[0], pos[1])

    def lerp0(ia, ib):
        t = dz[ia] / (dz[ia] - dz[ib])
        xy = (
            pts_xy[ia][0] + t * (pts_xy[ib][0] - pts_xy[ia][0]),
            pts_xy[ia][1] + t * (pts_xy[ib][1] - pts_xy[ia][1]),
        )
        z_eq = zt_vals[ia] + t * (zt_vals[ib] - zt_vals[ia])
        return xy, z_eq

    p01, z01 = lerp0(i0, i1)
    p02, z02 = lerp0(i0, i2)

    sub_list = [
        ([pts_xy[i0], p01, p02], [zt_vals[i0], z01, z02], [zr_vals[i0], z01, z02]),
        ([p01, pts_xy[i1], pts_xy[i2]], [z01, zt_vals[i1], zt_vals[i2]], [z01, zr_vals[i1], zr_vals[i2]]),
        ([p01, pts_xy[i2], p02], [z01, zt_vals[i2], z02], [z01, zr_vals[i2], z02]),
    ]
    ta = tcv = tfv = tca = tfa = 0.0
    for s_xy, s_zt, s_zr in sub_list:
        a, cv, fv, ca, fa = _integrate_sub_tri(s_xy, s_zt, s_zr, cut_mesh, fill_mesh)
        ta += a; tcv += cv; tfv += fv; tca += ca; tfa += fa
    return ta, tcv, tfv, tca, tfa


def narrow_phase_clip_integrate(t_verts, t_tris, r_verts, r_tris, candidate_pairs):
    t0 = time.perf_counter()
    cut_mesh = {"x": [], "y": [], "z": [], "i": [], "j": [], "k": []}
    fill_mesh = {"x": [], "y": [], "z": [], "i": [], "j": [], "k": []}

    overlap_area = cut_vol = fill_vol = cut_area = fill_area = 0.0
    hit_t = set()

    for ti, ri in candidate_pairs:
        t3 = t_verts[t_tris[ti]]
        r3 = r_verts[r_tris[ri]]
        poly = _clip_polygon_2d(t3[:, :2].tolist(), r3[:, :2].tolist())
        if len(poly) < 3:
            continue
        hit_t.add(int(ti))
        for k in range(1, len(poly) - 1):
            tri_xy = [poly[0], poly[k], poly[k + 1]]
            zt = [_eval_plane_z(t3, p) for p in tri_xy]
            zr = [_eval_plane_z(r3, p) for p in tri_xy]
            a, cv, fv, ca, fa = _integrate_sub_tri(tri_xy, zt, zr, cut_mesh, fill_mesh)
            overlap_area += a
            cut_vol += cv
            fill_vol += fv
            cut_area += ca
            fill_area += fa

    return {
        "intersecting_tris": len(hit_t),
        "overlap_area": overlap_area,
        "cut_vol": cut_vol,
        "fill_vol": fill_vol,
        "cut_area": cut_area,
        "fill_area": fill_area,
        "cpu_time": time.perf_counter() - t0,
        "cut_mesh": cut_mesh,
        "fill_mesh": fill_mesh,
    }
