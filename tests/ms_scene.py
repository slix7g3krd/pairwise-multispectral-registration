"""合成测试素材：多光谱数据、带畸变的波段、航带与通道排列。

只用于测试与演示，不参与 ``imaging`` 包的实际处理逻辑。
生成的数据是确定性的，方便比对。
"""

from __future__ import annotations

import math

import numpy as np


def geometry(shape):
    """返回 ``(yy, xx, px, py, r2)``；半径按半对角线归一化。"""

    h, w = shape
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    half = math.hypot(max(cx, w - 1 - cx), max(cy, h - 1 - cy)) or 1.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    px, py = xx - cx, yy - cy
    return yy, xx, px, py, (px * px + py * py) / (half * half)


def bilinear(plane, ys, xs):
    """反射延拓的双线性采样（与实现的约定一致）。"""

    plane = np.asarray(plane, dtype=np.float64)
    h, w = plane.shape
    ys = np.asarray(ys, dtype=np.float64)
    xs = np.asarray(xs, dtype=np.float64)

    def refl(idx, n):
        if n <= 1:
            return np.zeros_like(idx)
        period = 2 * (n - 1)
        m = np.mod(idx, period)
        return np.where(m < n, m, period - m)

    y0 = np.floor(ys)
    x0 = np.floor(xs)
    fy = ys - y0
    fx = xs - x0
    iy0 = refl(y0.astype(np.int64), h)
    iy1 = refl(y0.astype(np.int64) + 1, h)
    ix0 = refl(x0.astype(np.int64), w)
    ix1 = refl(x0.astype(np.int64) + 1, w)
    top = plane[iy0, ix0] + (plane[iy0, ix1] - plane[iy0, ix0]) * fx
    bot = plane[iy1, ix0] + (plane[iy1, ix1] - plane[iy1, ix0]) * fx
    return top + (bot - top) * fy


def make_scene(shape=(240, 320), *, seed: int = 7, texture: float = 0.35):
    """生成有角点结构、纹理适中的合成地物，返回 float64 [0,1]。"""

    h, w = shape
    yy, xx, _px, _py, _r2 = geometry(shape)
    rng = np.random.default_rng(seed)
    scene = np.full((h, w), 0.42)
    # 中低频结构：树冠 / 田块的团块。
    for _ in range(28):
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        r = rng.uniform(5, 22)
        scene += rng.uniform(0.08, 0.30) * np.exp(
            -(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
        )
    # 高频纹理：边缘、道路、树冠细节。
    for _ in range(60):
        fx, fy = rng.uniform(0.03, 0.42, 2)
        phase = rng.uniform(0, 2 * math.pi)
        scene += rng.uniform(0.02, 0.06) * np.sin(fx * xx + fy * yy + phase)
    scene += 0.03 * rng.standard_normal((h, w))
    scene = np.clip(scene, 0.0, 1.0)
    return np.clip(0.5 + (scene - 0.5) * (texture / 0.35), 0.0, 1.0)


def warp_band(plane, *, tx=0.0, ty=0.0, scale=1.0, k=0.0):
    """按畸变模型移动一个波段：``out(x) = plane(x - D(x))``。

    ``D(x) = t + ((scale-1) + k*r²) * p``。正的 ``k`` 表示镜头把内容向
    外推，边缘需要更大的校正位移。
    """

    yy, xx, px, py, r2 = geometry(plane.shape)
    factor = (scale - 1.0) + k * r2
    return bilinear(plane, yy - (ty + factor * py), xx - (tx + factor * px))


def band_from_scene(scene, *, gain=1.0, offset=0.0, invert=False, blur=0,
                    **warp):
    """由同一地物派生一个波段：可改变对比度 / 反转 / 模糊 / 几何。"""

    plane = 1.0 - scene if invert else scene
    if blur > 0:
        p = np.pad(plane, blur, mode="reflect")
        k = 2 * blur + 1
        acc = np.zeros_like(plane)
        for dy in range(k):
            for dx in range(k):
                acc += p[dy : dy + plane.shape[0], dx : dx + plane.shape[1]]
        plane = acc / (k * k)
    plane = plane * gain + offset
    if warp:
        plane = warp_band(plane, **warp)
    return np.clip(plane, 0.0, 1.0)


def make_dataset(shape=(240, 320), *, seed=7, order=("blue", "green", "red", "nir"),
                 distortion=True):
    """生成一份四波段数据集（按 ``order`` 的物理顺序排列）。"""

    scene = make_scene(shape, seed=seed)
    base = {"blue": 0.85, "green": 1.15, "red": 0.75, "nir": 1.30}
    bands = {}
    warps = {
        "blue": dict(tx=1.2, ty=-0.8, k=0.06 if distortion else 0.0),
        "green": dict(tx=-0.9, ty=1.1, k=0.05 if distortion else 0.0),
        "red": dict(tx=0.4, ty=0.3, k=0.03 if distortion else 0.0),
        "nir": dict(tx=-1.4, ty=0.6, k=0.08 if distortion else 0.0),
    }
    for role in ("blue", "green", "red", "nir"):
        bands[role] = band_from_scene(
            scene,
            gain=base[role],
            offset=0.05 * (role == "nir"),
            invert=(role == "nir"),
            blur=1 if role == "nir" else 0,
            **warps[role],
        )
    ordered = {role: bands[role] for role in order}
    return {"bands": ordered, "metadata": {"band_names": [r.upper()[0] for r in order]}}


def strip(shape=(120, 160), *, gain=1.0, offset=0.0, seed=11):
    """一条航带：同一地物叠加不同的曝光。"""

    return np.clip(make_scene(shape, seed=seed) * gain + offset, 0.0, 1.0)


def write_bands(path, planes, *, bit_depth=8):
    """把若干波段写成一个多页 TIFF，供 ``load_multispectral`` 读取。"""

    from PIL import Image

    if bit_depth == 8:
        frames = [Image.fromarray((np.clip(p, 0, 1) * 255).astype(np.uint8)) for p in planes]
    else:
        frames = [Image.fromarray((np.clip(p, 0, 1) * 65535).astype(np.uint16)) for p in planes]
    frames[0].save(path, save_all=True, append_images=frames[1:])
    return path
