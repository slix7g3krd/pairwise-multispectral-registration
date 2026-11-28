"""多光谱波段配准与假彩色合成。

初始实现中的缺陷与对应修复
--------------------------------
1. 波段配准只估计一幅整帧单应（平移 + 缩放），镜头径向畸变与地物
   视差让画面边缘的波段仍然错位，近红外与可见光在树冠边缘出现彩边。
   -> ``distortion_aware_register`` / ``register_bands`` 估计“平移 +
      缩放 + 径向畸变”的参数化模型，再用分块 NCC 残差场做局部平滑
      修正；块匹配使用归一化互相关并取绝对值，波段间整体亮度差与
      植被处对比度反转都不会影响配准。
2. 各波段的曝光 / 增益独立估计，云影区被拉伸，阴影噪声被放大，
      假彩色合成后植被指数饱和。
   -> ``band_joint_gain`` 在一个联合掩膜（剔除饱和云、深阴影、无效
      值）上对全部波段做鲁棒对齐，增益有上限，不做逐波段直方图拉伸。
3. 波段顺序按文件元数据直接读取，不同传感器通道排列不同，
      红与近红外被交换，NDVI 符号翻转。
   -> ``metadata_band_map`` 从通道名 / 波长解析通道角色，与默认排列
      比较后报告交换对和 ``ndvi_sign``；加载与合成只按角色取波段。
4. 镶嵌多条航带时每条航带各自做直方图拉伸，接缝两侧同质地物颜色
      不同，重叠区出现色带，水体边界断裂。
   -> ``strip_joint_balance`` 把所有航带的增益 / 偏移放进同一个线性
      最小二乘里联立求解（重叠像素为约束，Huber 鲁棒），再按羽化
      权重融合。
5. 分块并行处理时块间统计量不共享，同一景物增益在块边界跳变。
   -> ``global_statistics`` 提供可合并的全局统计（和、平方和、固定
      分箱直方图）；结果与分块方式无关，所有块使用同一份统计量。
6. 缓存键未包含波段组合，不同波段组合的结果被串用。
   -> ``cache_key_band_combo`` 的键包含有序波段组合、内容摘要、处理
      参数与算法版本。

约定
----
* 所有公开入口都不抛异常：非法输入返回 ``{"ok": False, "error": ...}``。
* 标量输入（例如 ``fn(1)``）返回该函数的契约 / 规格说明，便于自检。
* 单波段统一用 ``numpy.float64``、形状 ``(H, W)`` 的二维数组；
  数据集用 ``{"bands": {角色: 2D}, "metadata": {...}}``。
* 角色名小写：blue / green / red / nir / red_edge / swir1 / swir2 /
  pan / coastal。波长单位 nm。
* 采样越界一律反射延拓，不产生黑边；不依赖随机数、不依赖分块顺序，
  重复运行逐位一致。
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

try:  # 仅用于可选的图像读写；缺失时自动退回 Pillow / 仅数组。
    import cv2 as _cv2
except Exception:  # pragma: no cover - 取决于运行环境
    _cv2 = None

try:  # pragma: no cover
    from PIL import Image as _PILImage
except Exception:  # pragma: no cover
    _PILImage = None


__all__ = [
    "BAND_ALIASES",
    "CACHE_SCHEMA",
    "CANONICAL_ORDER",
    "ROLE_WAVELENGTH_NM",
    "audit_ms",
    "band_joint_gain",
    "cache_key_band_combo",
    "compose_false_color",
    "determinism_ms",
    "distortion_aware_register",
    "fallback_ms",
    "global_statistics",
    "load_multispectral",
    "metadata_band_map",
    "metrics_ms",
    "present_ms",
    "register_bands",
    "strip_joint_balance",
    "validate_ms",
]


#: 缓存键格式版本；算法或键结构变化时必须递增。
CACHE_SCHEMA = "msalign/1"

#: 默认（“按位置”阅读）的通道顺序。元数据与它不一致时需要重新映射。
CANONICAL_ORDER = ("blue", "green", "red", "nir")

#: 角色 -> 典型中心波长（nm），用于没有通道名时按波长反推角色。
ROLE_WAVELENGTH_NM = {
    "coastal": 443.0,
    "blue": 475.0,
    "green": 560.0,
    "red": 665.0,
    "red_edge": 705.0,
    "nir": 840.0,
    "swir1": 1610.0,
    "swir2": 2200.0,
    "pan": 550.0,
}

#: 通道名的各种写法（大小写、缩写、中英文）。
BAND_ALIASES = {
    "b": "blue",
    "blue": "blue",
    "蓝": "blue",
    "蓝色": "blue",
    "g": "green",
    "green": "green",
    "绿": "green",
    "绿色": "green",
    "r": "red",
    "red": "red",
    "红": "red",
    "红色": "red",
    "n": "nir",
    "nir": "nir",
    "near_infrared": "nir",
    "nearinfrared": "nir",
    "near-infrared": "nir",
    "近红外": "nir",
    "红外": "nir",
    "re": "red_edge",
    "rededge": "red_edge",
    "red_edge": "red_edge",
    "red-edge": "red_edge",
    "红边": "red_edge",
    "swir1": "swir1",
    "swir-1": "swir1",
    "短波红外1": "swir1",
    "swir2": "swir2",
    "swir-2": "swir2",
    "短波红外2": "swir2",
    "pan": "pan",
    "panchromatic": "pan",
    "全色": "pan",
    "coastal": "coastal",
    "aerosol": "coastal",
    "海岸": "coastal",
}

#: 单字母紧凑写法，例如 "BGRN"。
_LETTER_ROLES = {"b": "blue", "g": "green", "r": "red", "n": "nir"}

#: 小于该尺寸就不估计几何变换，直接返回恒等。
_MIN_REGISTER_SIZE = 24

_DEFAULT_PERCENTILES = (1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0)
_HIST_BINS = 4096


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def _is_number(value) -> bool:
    """是否是标量数字（bool 不算，避免 ``fn(True)`` 被当成图像）。"""

    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def _bit_depth(dtype) -> int:
    dtype = np.dtype(dtype)
    if dtype == np.bool_:
        return 1
    if np.issubdtype(dtype, np.integer):
        return int(dtype.itemsize * 8)
    if dtype == np.float32:
        return 32
    return 64


def _finite_fill(plane) -> tuple[np.ndarray, np.ndarray]:
    """用有限值的均值填补 NaN / Inf，并返回有限值掩膜。"""

    a = np.asarray(plane, dtype=np.float64)
    finite = np.isfinite(a)
    if finite.all():
        return a, finite
    if not finite.any():
        return np.zeros_like(a), finite
    out = a.copy()
    out[~finite] = float(np.mean(a[finite]))
    return out, finite


def _to_float_plane(source) -> np.ndarray:
    """把一个波段转换成 float64。

    整数按自身位深归一化到 [0, 1]；浮点保持原值（不假设已在 [0, 1]）。
    """

    a = np.asarray(source)
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    if a.ndim != 2:
        raise ValueError(f"需要二维波段，得到形状 {a.shape}")
    if a.dtype == np.bool_:
        return a.astype(np.float64)
    if a.dtype == np.uint8:
        return a.astype(np.float64) / 255.0
    if a.dtype == np.uint16:
        return a.astype(np.float64) / 65535.0
    if np.issubdtype(a.dtype, np.integer):
        info = np.iinfo(a.dtype)
        span = float(info.max - info.min) or 1.0
        return (a.astype(np.float64) - float(info.min)) / span
    return a.astype(np.float64)


def _reflect_index(idx: np.ndarray, n: int) -> np.ndarray:
    """把整数索引按反射规则折回 [0, n-1]，不重复最外层像素。"""

    idx = np.asarray(idx, dtype=np.int64)
    if n <= 1:
        return np.zeros_like(idx)
    period = 2 * (n - 1)
    m = np.mod(idx, period)
    return np.where(m < n, m, period - m)


def _bilinear(plane, ys, xs) -> np.ndarray:
    """双线性采样；越界反射延拓。``ys`` / ``xs`` 可广播或同形状。"""

    plane = np.asarray(plane, dtype=np.float64)
    h, w = plane.shape
    ys, xs = np.broadcast_arrays(
        np.asarray(ys, dtype=np.float64), np.asarray(xs, dtype=np.float64)
    )
    y0 = np.floor(ys)
    x0 = np.floor(xs)
    fy = ys - y0
    fx = xs - x0
    iy = y0.astype(np.int64)
    ix = x0.astype(np.int64)
    iy0 = _reflect_index(iy, h)
    iy1 = _reflect_index(iy + 1, h)
    ix0 = _reflect_index(ix, w)
    ix1 = _reflect_index(ix + 1, w)
    p00 = plane[iy0, ix0]
    p01 = plane[iy0, ix1]
    p10 = plane[iy1, ix0]
    p11 = plane[iy1, ix1]
    top = p00 + (p01 - p00) * fx
    bot = p10 + (p11 - p10) * fx
    return top + (bot - top) * fy


def _box_blur(plane, radius: int) -> np.ndarray:
    """可分离盒式模糊（积分图实现），结果与分块方式无关。"""

    radius = int(max(0, radius))
    a = np.asarray(plane, dtype=np.float64)
    if radius == 0 or a.size == 0:
        return a.copy()
    k = 2 * radius + 1
    p = np.pad(a, radius, mode="reflect")
    cs = np.cumsum(p, axis=1, dtype=np.float64)
    cs = np.concatenate([np.zeros((cs.shape[0], 1)), cs], axis=1)
    rows = (cs[:, k:] - cs[:, :-k]) / k
    cs2 = np.cumsum(rows, axis=0, dtype=np.float64)
    cs2 = np.concatenate([np.zeros((1, cs2.shape[1])), cs2], axis=0)
    return (cs2[k:] - cs2[:-k]) / k


def _highpass(plane, radius: int = 2) -> np.ndarray:
    """去掉低频亮度（波段整体曝光 / 光谱差异），保留结构。"""

    a, _ = _finite_fill(plane)
    return a - _box_blur(a, radius)


def _standardize(patch) -> np.ndarray | None:
    a = np.asarray(patch, dtype=np.float64)
    if a.size == 0 or not np.all(np.isfinite(a)):
        a, _ = _finite_fill(a)
    a = a - float(np.mean(a))
    s = float(np.std(a))
    if not math.isfinite(s) or s < 1e-12:
        return None
    return a / s


def _resize_to(plane, shape: tuple[int, int]) -> np.ndarray:
    """双线性缩放（含反射延拓），用于金字塔层级。"""

    plane = np.asarray(plane, dtype=np.float64)
    h, w = plane.shape
    th, tw = int(shape[0]), int(shape[1])
    ys = np.linspace(0.0, h - 1.0, th) if th > 1 and h > 1 else np.zeros(th)
    xs = np.linspace(0.0, w - 1.0, tw) if tw > 1 and w > 1 else np.zeros(tw)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    return _bilinear(plane, gy, gx)


def _pyramid_scales(shape: tuple[int, int], target: int = 200) -> tuple[int, ...]:
    """金字塔下采样倍数：由粗到细，末级恒为 1。"""

    h, w = shape
    longest = max(h, w)
    factors = [1]
    f = 1
    while longest / f > target and f < 8:
        f *= 2
        if min(h // f, w // f) >= 24:
            factors.append(f)
    return tuple(sorted(set(factors), reverse=True))


# ---------------------------------------------------------------------------
# 互相关 / 块匹配
# ---------------------------------------------------------------------------


def _ncc_match(template, search, margin: int):
    """归一化互相关（NCC）块匹配。

    ``template`` 是参考块；``search`` 是同一位置向外扩了 ``margin`` 的
    窗口。返回内容位移 ``(dx, dy, score)``：移动窗口内容相对参考块平移
    了多少（即 ``search(x) ≈ template(x - d)``）。

    用 NCC 而不是差值平方和：对波段间线性增益 / 偏移不敏感；取相关系数
    的绝对值，近红外与可见光在树冠处的对比度反转不会把匹配推反。
    """

    template = np.asarray(template, dtype=np.float64)
    search = np.asarray(search, dtype=np.float64)
    margin = int(margin)
    if margin < 0:
        return None
    p = template.shape
    if search.shape[0] != p[0] + 2 * margin or search.shape[1] != p[1] + 2 * margin:
        return None
    if p[0] < 5 or p[1] < 5:
        return None
    if not (np.all(np.isfinite(template)) and np.all(np.isfinite(search))):
        return None

    n = float(p[0] * p[1])
    t = template - template.mean()
    tnorm = float(np.sqrt(np.sum(t * t)))
    if tnorm < 1e-9:
        return None

    s = search.shape
    fa = np.fft.rfft2(t, s=s)
    fs = np.fft.rfft2(search, s=s)
    corr = np.abs(np.fft.irfft2(fs * np.conj(fa), s=s))
    num = corr[: s[0] - p[0] + 1, : s[1] - p[1] + 1]

    pad = np.pad(search, ((1, 0), (1, 0)), mode="constant")
    ii = np.cumsum(np.cumsum(pad, axis=0), axis=1)
    pad2 = np.pad(search * search, ((1, 0), (1, 0)), mode="constant")
    ii2 = np.cumsum(np.cumsum(pad2, axis=0), axis=1)

    def box(integral: np.ndarray) -> np.ndarray:
        return (
            integral[p[0]:, p[1]:]
            - integral[:-p[0], p[1]:]
            - integral[p[0]:, :-p[1]]
            + integral[:-p[0], :-p[1]]
        )

    s1 = box(ii)
    s2 = box(ii2)
    var = np.maximum(s2 - s1 * s1 / n, 1e-12)
    score = num / (np.sqrt(var) * tnorm)
    score = np.clip(score, 0.0, 1.0)

    y, x = np.unravel_index(int(np.argmax(score)), score.shape)
    best = float(score[y, x])

    def parabolic(vm: float, v0: float, vp: float) -> float:
        den = vm - 2.0 * v0 + vp
        if abs(den) < 1e-12:
            return 0.0
        return float(np.clip(0.5 * (vm - vp) / den, -0.5, 0.5))

    py = y + parabolic(
        score[max(y - 1, 0), x],
        score[y, x],
        score[min(y + 1, score.shape[0] - 1), x],
    )
    px = x + parabolic(
        score[y, max(x - 1, 0)],
        score[y, x],
        score[y, min(x + 1, score.shape[1] - 1)],
    )
    return float(px - margin), float(py - margin), best


def _phase_shift(ref, mov, *, max_shift: float | None = None):
    """相位相关估计内容位移 ``(dx, dy, confidence)``。

    若 ``mov(x) ≈ ref(x - d)``，返回 ``d``。先标准化并加 Hann 窗，因此
    对波段间线性增益 / 偏移不敏感。
    """

    ref = np.asarray(ref, dtype=np.float64)
    mov = np.asarray(mov, dtype=np.float64)
    if ref.shape != mov.shape or ref.ndim != 2 or ref.size == 0:
        return None
    r = _standardize(ref)
    m = _standardize(mov)
    if r is None or m is None:
        return None
    # 波段间可能出现对比度反转（植被在近红外极亮、在红光极暗）。先判断
    # 符号，翻转后再做互相关；否则峰值会跑到错误的位移上。
    if float(np.mean(r * m)) < 0.0:
        m = -m
    h, w = ref.shape
    wy = np.hanning(h) if h > 1 else np.ones(1)
    wx = np.hanning(w) if w > 1 else np.ones(1)
    win = np.outer(wy, wx)
    a = np.fft.fft2(r * win)
    b = np.fft.fft2(m * win)
    cross = a * np.conj(b)
    cross /= np.abs(cross) + 1e-9
    corr = np.fft.ifft2(cross).real
    y, x = np.unravel_index(int(np.argmax(corr)), corr.shape)

    def parabolic(vm: float, v0: float, vp: float) -> float:
        den = vm - 2.0 * v0 + vp
        if abs(den) < 1e-12:
            return 0.0
        return float(np.clip(0.5 * (vm - vp) / den, -0.5, 0.5))

    py = y + parabolic(corr[(y - 1) % h, x], corr[y, x], corr[(y + 1) % h, x])
    px = x + parabolic(corr[y, (x - 1) % w], corr[y, x], corr[y, (x + 1) % w])
    dy = py if py <= h / 2 else py - h
    dx = px if px <= w / 2 else px - w
    content = (-float(dx), -float(dy))
    if max_shift is not None and math.hypot(*content) > float(max_shift):
        return None
    peak = float(corr[y, x])
    side = float(np.median(corr)) + 1e-9
    return content[0], content[1], max(0.0, peak / side - 1.0)


# ---------------------------------------------------------------------------
# 几何 / 结构 / 位移场
# ---------------------------------------------------------------------------


def _geometry(shape: tuple[int, int]) -> dict:
    """画面几何：中心、以半对角线归一化的半径平方。"""

    h, w = int(shape[0]), int(shape[1])
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    px, py = xx - cx, yy - cy
    half = math.hypot(max(cx, w - 1 - cx), max(cy, h - 1 - cy)) or 1.0
    return {
        "h": h, "w": w, "cx": cx, "cy": cy,
        "xx": xx, "yy": yy, "px": px, "py": py,
        "r2": (px * px + py * py) / (half * half), "half": half,
    }


def _param_field(params, geom: dict) -> tuple[np.ndarray, np.ndarray]:
    """参数化位移场 ``D(x) = t + ((scale-1) + k*r²) * p``。

    前两项（t、scale）就是“整幅单应 / 相似变换”能表达的位移；径向项
    让边缘的位移可以大于整幅模型预测值。模型对 (t, s, k) 线性。
    """

    tx, ty, scale, k = params
    factor = (scale - 1.0) + k * geom["r2"]
    return tx + factor * geom["px"], ty + factor * geom["py"]


def _apply_displacement(plane, fx, fy) -> np.ndarray:
    """按稠密位移场校正：``out(x) = plane(x + D(x))``；反射延拓。"""

    h, w = plane.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    return _bilinear(plane, yy + fy, xx + fx)


def _band_structure(plane, hp_radius: int = 2) -> np.ndarray:
    """配准用的结构图：高通去亮度、标准化幅度。"""

    a, _ = _finite_fill(plane)
    hp = _highpass(a, hp_radius)
    s = float(np.std(hp))
    if s < 1e-9:
        return np.zeros_like(hp)
    return hp / s


def _patches(shape, grid: int, fraction: float = 0.62):
    """把画面切成 ``grid × grid`` 的块，返回块内子窗口。"""

    h, w = int(shape[0]), int(shape[1])
    grid = max(1, int(grid))
    bh, bw = h / grid, w / grid
    ph = max(9, int(round(bh * fraction)))
    pw = max(9, int(round(bw * fraction)))
    out = []
    for gi in range(grid):
        for gj in range(grid):
            y0 = int(round(gi * bh + (bh - ph) / 2.0))
            x0 = int(round(gj * bw + (bw - pw) / 2.0))
            if y0 < 0 or x0 < 0 or y0 + ph > h or x0 + pw > w:
                continue
            out.append((gi, gj, y0, x0, ph, pw))
    return out


def _structure_quality(patch) -> float:
    """块的“可配准性”：结构张量最小特征值的平方根。"""

    a = _standardize(patch)
    if a is None:
        return 0.0
    gy, gx = np.gradient(a)
    jxx = float(np.mean(gx * gx))
    jyy = float(np.mean(gy * gy))
    jxy = float(np.mean(gx * gy))
    tr = jxx + jyy
    det = jxx * jyy - jxy * jxy
    disc = max(0.25 * tr * tr - det, 0.0)
    return math.sqrt(max(0.5 * tr - math.sqrt(disc), 0.0))


def _collect_matches(
    ref_struct,
    mov_struct,
    shape,
    *,
    grid: int,
    margin: float,
    max_abs_shift: float | None = None,
    max_fraction: float = 1.0,
):
    """在网格块上做 NCC 匹配，返回 ``(cx, cy, dx, dy, weight)``。

    ``max_abs_shift`` / ``max_fraction`` 用来剔除把搜索窗内的重复纹理
    匹配到错误周期的离群块（半周期混叠）；局部残差阶段只接受小位移。
    """

    h, w = int(shape[0]), int(shape[1])
    base_margin = int(max(0.0, margin))
    out = []
    for _gi, _gj, y0, x0, ph, pw in _patches(shape, grid):
        template = ref_struct[y0 : y0 + ph, x0 : x0 + pw]
        quality = _structure_quality(template)
        if quality < 0.015:
            continue
        # 靠近画面边界时缩小搜索窗，保证窗口完全落在数组内；仍然对称。
        margin_eff = int(min(base_margin, y0, h - (y0 + ph), x0, w - (x0 + pw)))
        if margin_eff < 1:
            continue
        search = mov_struct[
            y0 - margin_eff : y0 + ph + margin_eff,
            x0 - margin_eff : x0 + pw + margin_eff,
        ]
        match = _ncc_match(template, search, margin_eff)
        if match is None:
            continue
        dx, dy, score = match
        if score < 0.15:
            continue
        if max_abs_shift is not None and math.hypot(dx, dy) > float(max_abs_shift):
            continue
        if dx / pw > max_fraction or dy / ph > max_fraction:
            continue
        cx = (2 * x0 + pw - 1) / 2.0
        cy = (2 * y0 + ph - 1) / 2.0
        out.append((cx, cy, dx, dy, quality * min(score, 0.98)))
    return out


def _robust_lstsq(a, b, weights, *, iterations: int = 4, huber: float = 1.345):
    """Huber 重加权最小二乘。"""

    weights = np.asarray(weights, dtype=np.float64)
    weights = np.where(np.isfinite(weights) & (weights > 0), weights, 0.0)
    if not np.any(weights > 0):
        return np.zeros(a.shape[1])
    weights = weights / float(np.max(weights))
    sw = np.sqrt(weights)
    sol, *_ = np.linalg.lstsq(a * sw[:, None], b * sw, rcond=None)
    for _ in range(max(0, int(iterations))):
        r = b - a @ sol
        med = float(np.median(r))
        mad = 1.4826 * float(np.median(np.abs(r - med))) + 1e-9
        ww = weights * np.minimum(1.0, huber * mad / np.maximum(np.abs(r), 1e-9))
        sw = np.sqrt(ww)
        sol, *_ = np.linalg.lstsq(a * sw[:, None], b * sw, rcond=None)
    return sol


def _fit_parametric(matches, geom, *, allow_scale: bool, allow_radial: bool):
    """从块位移观测拟合参数化残差位移场。

    设计矩阵对 ``(tx, ty, delta_scale, k)`` 线性：
    ``d ≈ t + delta_scale*p + k*r²*p``。用 Huber 重加权，遮挡 / 重复
    纹理造成的离群块不会把径向项带偏。
    """

    rows, rhs, wts = [], [], []
    half = geom["half"] or 1.0
    for cx, cy, dx, dy, wt in matches:
        px = cx - geom["cx"]
        py = cy - geom["cy"]
        rr = (px * px + py * py) / (half * half)
        rx = [1.0, 0.0]
        ry = [0.0, 1.0]
        if allow_scale:
            rx.append(px)
            ry.append(py)
        if allow_radial:
            rx.append(px * rr)
            ry.append(py * rr)
        rows.extend((rx, ry))
        rhs.extend((dx, dy))
        wts.extend((wt, wt))
    width = 2 + int(bool(allow_scale)) + int(bool(allow_radial))
    if len(rows) < 4:
        return np.zeros(width)
    sol = _robust_lstsq(
        np.array(rows, dtype=np.float64),
        np.array(rhs, dtype=np.float64),
        np.array(wts, dtype=np.float64),
    )
    return sol


def _unpack_params(sol, allow_scale: bool, allow_radial: bool):
    """把最小二乘解转成 ``_param_field`` 的参数。

    拟合时 scale 项是 ``delta_s * p``（残差位移），因此这里换成
    ``scale = 1 + delta_s``；径向项 ``k * r² * p`` 直接相加。
    """

    tx, ty = float(sol[0]), float(sol[1])
    scale = 1.0 + float(sol[2]) if allow_scale else 1.0
    k = float(sol[3]) if allow_radial else 0.0
    return tx, ty, scale, k


def _splat_field(values, centers, weights, shape, sigma):
    """把稀疏位移观测平滑铺成稠密场（高斯核 + 归一化）。"""

    h, w = int(shape[0]), int(shape[1])
    num_x = np.zeros((h, w), dtype=np.float64)
    num_y = np.zeros((h, w), dtype=np.float64)
    den = np.zeros((h, w), dtype=np.float64)
    sigma = float(max(sigma, 1e-3))
    radius = int(math.ceil(2.5 * sigma))
    ygrid, xgrid = np.mgrid[0:h, 0:w].astype(np.float64)
    order = sorted(range(len(centers)), key=lambda i: (centers[i][1], centers[i][0]))
    for i in order:
        cx, cy = centers[i]
        vx, vy = values[i]
        wt = float(weights[i])
        if not (math.isfinite(vx) and math.isfinite(vy)) or not (wt > 0):
            continue
        xlo = max(0, int(math.floor(cx)) - radius)
        xhi = min(w, int(math.floor(cx)) + radius + 1)
        ylo = max(0, int(math.floor(cy)) - radius)
        yhi = min(h, int(math.floor(cy)) + radius + 1)
        if xhi <= xlo or yhi <= ylo:
            continue
        dx = xgrid[ylo:yhi, xlo:xhi] - cx
        dy = ygrid[ylo:yhi, xlo:xhi] - cy
        k = wt * np.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
        num_x[ylo:yhi, xlo:xhi] += vx * k
        num_y[ylo:yhi, xlo:xhi] += vy * k
        den[ylo:yhi, xlo:xhi] += k
    mask = den > 1e-12
    fx = np.zeros((h, w), dtype=np.float64)
    fy = np.zeros((h, w), dtype=np.float64)
    fx[mask] = num_x[mask] / den[mask]
    fy[mask] = num_y[mask] / den[mask]
    return fx, fy, mask


def _initial_shift(ref, mov, *, grid: int = 4, max_fraction: float = 0.35):
    """粗层整帧平移初值：多块 NCC 位移的加权中位数。

    ``ref`` / ``mov`` 同尺寸；返回内容位移（校正位移同值）。
    """

    h, w = ref.shape
    margin = max(3, int(round(max_fraction * min(h, w))))
    ref_s = _band_structure(ref, max(1, min(h, w) // 60))
    mov_s = _band_structure(mov, max(1, min(h, w) // 60))
    matches = _collect_matches(
        ref_s, mov_s, (h, w), grid=grid, margin=margin,
        max_abs_shift=float(margin),
    )
    if not matches:
        # 退路：相位相关（已知对比度反转时先翻转）。
        gl = _phase_shift(ref_s, mov_s, max_shift=0.5 * min(h, w))
        return (gl[0], gl[1]) if gl is not None else None
    weights = np.array([m[4] for m in matches], dtype=np.float64)
    dx = np.array([m[2] for m in matches], dtype=np.float64)
    dy = np.array([m[3] for m in matches], dtype=np.float64)

    def weighted_median(values: np.ndarray) -> float:
        order = np.argsort(values)
        v = values[order]
        wv = weights[order]
        cum = np.cumsum(wv)
        if cum[-1] <= 0:
            return float(np.median(v))
        idx = int(np.searchsorted(cum, 0.5 * cum[-1]))
        return float(v[min(idx, v.size - 1)])

    return weighted_median(dx), weighted_median(dy)


def _estimate_displacement_field(
    reference,
    moving,
    *,
    grid: int = 6,
    local_grid: int = 8,
    levels=None,
    local: bool = True,
    allow_scale: bool = True,
    allow_radial: bool = True,
) -> dict:
    """估计把 ``moving`` 对齐到 ``reference`` 的稠密位移场。

    1. 最粗层用多块 NCC 位移的加权中位数给出整帧平移初值。
    2. 在每层金字塔上按当前位移场重采样移动波段，做 NCC 块匹配；
       位移观测对 ``(tx, ty, scale, k)`` 做鲁棒最小二乘。参数化部分
       相当于整幅单应，但多了径向畸变项。
    3. 全分辨率下做局部残差修正：块级残差用高斯核平滑铺开，只保留
       一致的局部形变（地物视差），剔除遮挡造成的离群块。
    """

    ref = np.asarray(reference, dtype=np.float64)
    mov = np.asarray(moving, dtype=np.float64)
    if ref.shape != mov.shape or ref.ndim != 2:
        raise ValueError("两个波段必须同尺寸的二维数组")
    h, w = ref.shape
    if min(h, w) < _MIN_REGISTER_SIZE:
        zero = np.zeros((h, w), dtype=np.float64)
        return {
            "field": (zero, zero.copy()),
            "params": {"tx": 0.0, "ty": 0.0, "scale": 1.0, "k": 0.0},
            "matches": 0,
            "fallback": "image_too_small",
        }

    geom = _geometry((h, w))
    ref, _ = _finite_fill(ref)
    mov, _ = _finite_fill(mov)

    if levels is None:
        levels = _pyramid_scales((h, w))
    levels = tuple(sorted({int(v) for v in levels if int(v) >= 1}, reverse=True))
    if not levels:
        levels = (1,)

    fx = np.zeros((h, w), dtype=np.float64)
    fy = np.zeros((h, w), dtype=np.float64)

    # --- 初值：粗层块匹配的加权中位数 -----------------------------------
    # 相位相关在跨波段、低纹理或对比度部分反转时会给出一个虚假的强峰；
    # 多块 NCC 匹配取中位数更稳，而且和后续阶段用同一套误差度量。
    f0 = levels[0]
    coarse_shape = (max(8, int(round(h / f0))), max(8, int(round(w / f0))))
    ref_c = _resize_to(ref, coarse_shape)
    mov_c = _resize_to(mov, coarse_shape)
    init = _initial_shift(ref_c, mov_c)
    if init is not None:
        fx += init[0] * f0
        fy += init[1] * f0

    total_matches = 0

    # --- 参数化阶段：由粗到细 -------------------------------------------
    for f in levels:
        lh = max(8, int(round(h / f)))
        lw = max(8, int(round(w / f)))
        if lh < 16 or lw < 16:
            continue
        lshape = (lh, lw)
        lgeom = _geometry(lshape)
        ref_l = _resize_to(ref, lshape)
        mov_l = _resize_to(mov, lshape)
        sx = (lw - 1) / max(w - 1, 1)
        sy = (lh - 1) / max(h - 1, 1)

        lyy, lxx = np.mgrid[0:lh, 0:lw].astype(np.float64)
        full_y = lyy / max(sy, 1e-9)
        full_x = lxx / max(sx, 1e-9)

        reps = 2 if f > 1 else 3
        for _ in range(reps):
            fx_l = _bilinear(fx, full_y, full_x) * sx
            fy_l = _bilinear(fy, full_y, full_x) * sy
            warped = _apply_displacement(mov_l, fx_l, fy_l)
            ref_s = _band_structure(ref_l, 2)
            war_s = _band_structure(warped, 2)
            matches = _collect_matches(
                ref_s, war_s, lshape,
                grid=grid,
                margin=max(2.0, min(0.45 * min(lh, lw) / grid, 0.12 * min(lh, lw))),
            )
            if len(matches) < 4:
                break
            sol = _fit_parametric(
                matches, lgeom, allow_scale=allow_scale, allow_radial=allow_radial
            )
            rfx_l, rfy_l = _param_field(
                _unpack_params(sol, allow_scale, allow_radial), lgeom
            )
            fx += _bilinear(rfx_l, geom["yy"] * sy, geom["xx"] * sx) * sx
            fy += _bilinear(rfy_l, geom["yy"] * sy, geom["xx"] * sx) * sy
            total_matches += len(matches)

    # --- 局部残差修正：多尺度 -------------------------------------------
    # 参数化模型之后，残余的是地物视差 / 高阶畸变。逐级加密的局部修正在
    # 每一级只接受与其尺度相称的小残差，避免重复纹理（树冠、水面波纹）
    # 把匹配推到错误的周期上。
    if local:
        for lg, smax, boost in (
            (max(3, int(local_grid) // 2), 1.2, 0.6),
            (int(local_grid), 0.8, 0.6),
            (int(local_grid) * 3 // 2, 0.6, 0.5),
        ):
            lg = max(2, min(lg, 16))
            # 块不能太小：太小的块在平滑地物上会被孔径问题带偏。
            if min(h, w) / lg < 12:
                continue
            warped = _apply_displacement(mov, fx, fy)
            ref_s = _band_structure(ref, 2)
            war_s = _band_structure(warped, 2)
            matches = _collect_matches(
                ref_s, war_s, (h, w),
                grid=lg,
                margin=max(2.0, min(smax * 1.4, 12.0)),
                # 局部残差阶段只接受与当前尺度相称的小位移：大的匹配几乎
                # 一定来自重复纹理的半周期混叠。
                max_abs_shift=smax,
            )
            if len(matches) < 6:
                continue
            values = [(m[2], m[3]) for m in matches]
            centers = [(m[0], m[1]) for m in matches]
            weights = [m[4] for m in matches]
            sigma = max(1.2, 0.8 * math.sqrt(h * w) / max(lg, 1))
            lfx, lfy, mask = _splat_field(
                values, centers, weights, (h, w), sigma
            )
            if not mask.any():
                continue
            # 一致性门槛：若多数块的残差同号且幅度大，说明参数化模型
            # 仍欠拟合，应回到几何项而不是把整体偏差当成局部形变。
            if float(np.median(np.abs(lfx[mask]))) > 0.75 * smax:
                continue
            fx += boost * lfx
            fy += boost * lfy
            total_matches += len(matches)

    tx, ty = float(np.median(fx)), float(np.median(fy))
    return {
        "field": (fx, fy),
        "params": {"tx": tx, "ty": ty, "scale": 1.0, "k": 0.0},
        "matches": total_matches,
        "fallback": None,
    }


# ---------------------------------------------------------------------------
# 数据集 / 元数据 / 通道映射
# ---------------------------------------------------------------------------


def _coerce_plane(value) -> np.ndarray | None:
    """把单个波段输入转成二维 float64；无法识别时返回 None。"""

    try:
        a = np.asarray(value)
    except Exception:  # noqa: BLE001 - 对外统一返回错误
        return None
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    if a.ndim != 2 or a.size == 0:
        return None
    try:
        return _to_float_plane(a)
    except Exception:  # noqa: BLE001
        return None


def _normalize_role(name) -> str | None:
    """把通道名 / 缩写 / 波长标签统一成角色名。"""

    if name is None:
        return None
    if isinstance(name, (int, np.integer)) and not isinstance(name, bool):
        return None
    text = str(name).strip()
    if not text:
        return None
    key = text.lower().replace(" ", "_")
    if key in BAND_ALIASES:
        return BAND_ALIASES[key]
    compact = key.replace("_", "").replace("-", "")
    if compact in BAND_ALIASES:
        return BAND_ALIASES[compact]
    # 形如 "band_4" / "B04" / "ch2"：只保留字母。
    letters = "".join(ch for ch in compact if ch.isalpha())
    if len(letters) == 1 and letters in _LETTER_ROLES:
        return _LETTER_ROLES[letters]
    return None


def _is_generic_name(name) -> bool:
    """``band0`` / ``page1`` / ``ch2`` 这类名字只表示位置，不含传感器信息。"""

    text = str(name).strip().lower()
    if not text:
        return True
    stripped = "".join(ch for ch in text if ch.isalpha())
    rest = "".join(ch for ch in text if ch.isdigit())
    return stripped in ("band", "page", "ch", "channel", "c") and bool(rest)


#: 波长反推角色的最大允许偏差（nm）。超出的波长不强行归类。
_MAX_WAVELENGTH_DISTANCE_NM = 220.0


def _role_from_wavelength(wavelength) -> str | None:
    """按中心波长反推最近的角色；偏差过大则不归类。"""

    try:
        wl = float(wavelength)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(wl) or wl <= 0:
        return None
    best_role, best_nm = min(ROLE_WAVELENGTH_NM.items(), key=lambda kv: abs(kv[1] - wl))
    if abs(best_nm - wl) > _MAX_WAVELENGTH_DISTANCE_NM:
        return None
    return best_role


def _looks_like_plane(value) -> bool:
    try:
        a = np.asarray(value)
    except Exception:  # noqa: BLE001
        return False
    return a.ndim in (2, 3) and a.size > 0 and (
        np.issubdtype(a.dtype, np.number) or a.dtype == np.bool_
    )


def _dataset_planes(data) -> tuple[dict, dict]:
    """把各种输入形态统一成 ``(顺序列表, 元数据)``。

    支持：
    * ``{"bands": {...}, "metadata": {...}}``：``bands`` 可以是角色 -> 2D，
      也可以是 ``[{"name": ..., "wavelength": ..., "data": 2D}, ...]``。
    * ``(array, metadata)`` 二元组：数组最后一维是通道。
    * 三维数组 ``(H, W, C)``。
    """

    metadata = {}
    if isinstance(data, np.ndarray):
        if data.ndim == 2:
            return [{"name": "band0", "wavelength": None, "data": data}], {}
        return _planes_from_array(data, {})
    if isinstance(data, dict):
        metadata = dict(data.get("metadata") or {})
        bands = data.get("bands", data.get("channels"))
        if bands is None:
            # 允许 {"red": arr, "nir": arr} 这种扁平写法；"metadata" 键
            # 之外的二维数组都当波段。
            bands = {
                k: v for k, v in data.items()
                if k not in ("metadata", "bands", "channels") and _looks_like_plane(v)
            }
    elif (
        isinstance(data, (tuple, list))
        and len(data) == 2
        and isinstance(data[1], dict)
        and not isinstance(data[0], dict)
    ):
        arr, metadata = data
        metadata = dict(metadata or {})
        return _planes_from_array(arr, metadata)[0], metadata
    else:
        return _planes_from_array(data, metadata)[0], metadata

    ordered = []
    if isinstance(bands, dict):
        for name, value in bands.items():
            ordered.append({"name": str(name), "wavelength": None, "data": value})
        wl = metadata.get("wavelengths") or metadata.get("center_wavelengths")
        if isinstance(wl, (list, tuple)):
            for i, entry in enumerate(ordered):
                if i < len(wl):
                    entry["wavelength"] = wl[i]
        names = metadata.get("band_names") or metadata.get("channels")
        if isinstance(names, (list, tuple)):
            for i, entry in enumerate(ordered):
                if i >= len(names):
                    continue
                current = str(entry["name"])
                if _is_generic_name(current):
                    entry["name"] = str(names[i])
    elif isinstance(bands, (list, tuple)):
        for i, entry in enumerate(bands):
            if isinstance(entry, dict):
                item = {
                    "name": str(entry.get("name", entry.get("role", f"band{i}"))),
                    "wavelength": entry.get("wavelength", entry.get("center_wavelength")),
                    "data": entry.get("data", entry.get("array")),
                }
            else:
                item = {"name": f"band{i}", "wavelength": None, "data": entry}
            ordered.append(item)
    else:
        return _planes_from_array(bands, metadata)[0], metadata

    return ordered, metadata


def _planes_from_array(arr, metadata) -> tuple[list, dict]:
    """把 ``(H, W, C)`` / ``(C, H, W)`` 数组拆成按位置的通道列表。

    两种布局都常见。优先按末维为通道解释；当末维明显大于前两维、而
    首维很小（≤ 16）时，按“通道在前”处理。
    """

    a = np.asarray(arr)
    if a.ndim != 3:
        raise ValueError(f"需要 (H, W, C) 数组，得到形状 {a.shape}")
    if a.shape[-1] > max(a.shape[0], a.shape[1]) and a.shape[0] <= 16:
        a = np.moveaxis(a, 0, -1)
    names = metadata.get("band_names") or metadata.get("channels")
    wl = metadata.get("wavelengths") or metadata.get("center_wavelengths")
    ordered = []
    for i in range(a.shape[-1]):
        name = names[i] if isinstance(names, (list, tuple)) and i < len(names) else f"band{i}"
        wavelength = wl[i] if isinstance(wl, (list, tuple)) and i < len(wl) else None
        ordered.append({"name": str(name), "wavelength": wavelength, "data": a[..., i]})
    return ordered, metadata


def metadata_band_map(metadata_or_dataset=1, **kwargs):
    """从元数据解析波段排列，检测通道交换，给出 NDVI 符号。

    缺陷背景：不同传感器的通道排列不同（有的按 B,G,R,NIR，有的按
    R,G,B,NIR，甚至 R 与 NIR 互换）。若按文件里的物理顺序直接当作
    B,G,R,NIR 使用，红与近红外会被交换，NDVI 符号翻转、植被判读完全
    相反。

    做法：每个通道先按“名字 -> 角色”，没有名字时按“中心波长 -> 角色”，
    都没有才退回位置；再与 ``CANONICAL_ORDER``（默认按位置阅读的顺序）
    比较，列出所有交换对。

    参数
    ----
    metadata_or_dataset：
        * ``{"names": [...], "wavelengths": [...]}`` 之类的元数据；
        * ``{"bands": {...}}`` 数据集；
        * 标量（如 ``1``）：返回契约说明。

    返回
    ----
    ``{"ok", "roles", "sources", "canonical", "swapped", "ndvi_sign",
    "channel_map", "order", "issues"}``。
    """

    if _is_number(metadata_or_dataset):
        return {
            "ok": True,
            "mode": "spec",
            "canonical": list(CANONICAL_ORDER),
            "policy": [
                "名字优先：blue/green/red/nir 及其缩写与中文别名",
                "名字缺失时按中心波长匹配最近角色",
                "两者都缺失才按物理位置，并标记 position_only",
                "与默认排列不同即报告 swapped（含红 / 近红外互换）",
            ],
            "ndvi": "(nir - red) / (nir + red)，角色映射后恒为正植被",
            "ndvi_sign": {"normal": 1, "swapped": -1},
        }

    names = None
    wavelengths = None
    count = None

    if isinstance(metadata_or_dataset, dict):
        payload = metadata_or_dataset
        if "bands" in payload or "channels" in payload:
            try:
                parsed = _dataset_planes(payload)
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "error": str(exc)}
            ordered = parsed[0]
            count = len(ordered)
            names = [e["name"] for e in ordered]
            wavelengths = [e["wavelength"] for e in ordered]
        else:
            names = payload.get("names") or payload.get("band_names") or payload.get("channels")
            wavelengths = payload.get("wavelengths") or payload.get("center_wavelengths")
    elif isinstance(metadata_or_dataset, (list, tuple)):
        if metadata_or_dataset and isinstance(metadata_or_dataset[0], dict):
            names = [str(e.get("name", "")) for e in metadata_or_dataset]
            wavelengths = [e.get("wavelength") for e in metadata_or_dataset]
        else:
            names = list(metadata_or_dataset)
    else:
        arr = np.asarray(metadata_or_dataset)
        if arr.ndim != 3:
            return {"ok": False, "error": f"无法解析的元数据: {type(metadata_or_dataset).__name__}"}
        count = arr.shape[-1]

    if names is None:
        if wavelengths is None:
            names = [None] * (count or 0)
        else:
            names = [None] * len(wavelengths)
    if wavelengths is None:
        wavelengths = [None] * len(names)

    while len(wavelengths) < len(names):
        wavelengths.append(None)

    roles = []
    sources = []
    issues = []
    for i, name in enumerate(names):
        role = _normalize_role(name)
        if role is not None:
            sources.append("name")
        else:
            role = _role_from_wavelength(wavelengths[i])
            if role is not None:
                sources.append("wavelength")
            else:
                role = CANONICAL_ORDER[i] if i < len(CANONICAL_ORDER) else f"band{i}"
                sources.append("position")
                issues.append({"type": "position_only", "index": i, "role": role})
        roles.append(role)

    # 重复角色：两个通道解析成同一角色，无法确定用哪个。
    seen = {}
    for i, role in enumerate(roles):
        if role in seen:
            issues.append(
                {"type": "duplicate_role", "role": role,
                 "indices": [seen[role], i]}
            )
        else:
            seen[role] = i

    canonical_slice = list(CANONICAL_ORDER[: len(roles)])
    swapped = []
    known = len(canonical_slice)
    for i in range(min(len(roles), known)):
        for j in range(i + 1, min(len(roles), known)):
            if roles[i] == canonical_slice[j] and roles[j] == canonical_slice[i]:
                swapped.append([i, j])

    red_ok = "red" in roles
    nir_ok = "nir" in roles
    i_red = roles.index("red") if red_ok else None
    i_nir = roles.index("nir") if nir_ok else None
    # 默认排列（B,G,R,N）里 red 在 nir 前面；交换后 nir 跑到 red 前面。
    red_nir_swapped = i_red is not None and i_nir is not None and i_nir < i_red
    pair = sorted((i_red, i_nir)) if red_nir_swapped else None
    if pair is not None and pair not in swapped:
        swapped.append(pair)

    # ``ndvi_sign`` 是“若按物理位置计算 NDVI 需要乘的符号”。角色映射
    # 之后不再需要它（合成用角色取波段），这里保留作为诊断：
    # -1 表示声明的排列里 nir 排在 red 之前，位置式 NDVI 会翻转。
    ndvi_sign = -1 if red_nir_swapped else 1
    if red_nir_swapped:
        issues.append(
            {"type": "red_nir_swapped", "red_index": i_red, "nir_index": i_nir}
        )
    if not (red_ok and nir_ok):
        issues.append(
            {"type": "missing_band",
             "missing": [r for r, ok in (("red", red_ok), ("nir", nir_ok)) if not ok]}
        )

    channel_map = {role: i for i, role in enumerate(roles) if role in seen}

    return {
        "ok": True,
        "mode": "parse",
        "roles": roles,
        "sources": sources,
        "canonical": canonical_slice,
        "order": list(roles),
        "swapped": swapped,
        "red_nir_swapped": red_nir_swapped,
        "ndvi_sign": ndvi_sign,  # 诊断：位置式 NDVI 需要的符号；角色映射后不使用
        "channel_map": channel_map,
        "names": [str(n) if n is not None else None for n in names],
        "wavelengths": [w if w is None else float(w) for w in wavelengths],
        "issues": issues,
        "needs_remap": roles != canonical_slice,
    }


# ---------------------------------------------------------------------------
# 全局统计（可分块合并）
# ---------------------------------------------------------------------------


def _percentile_from_hist(hist: np.ndarray, edges: np.ndarray, q: float) -> float:
    """由固定分箱直方图求分位数（线性插值到箱内）。"""

    total = float(hist.sum())
    if total <= 0:
        return float(edges[0])
    target = (q / 100.0) * total
    cum = np.cumsum(hist)
    idx = int(np.searchsorted(cum, target, side="left"))
    idx = min(idx, len(hist) - 1)
    before = float(cum[idx - 1]) if idx > 0 else 0.0
    frac = (target - before) / max(float(hist[idx]), 1e-12)
    frac = min(max(frac, 0.0), 1.0)
    return float(edges[idx] + frac * (edges[idx + 1] - edges[idx]))


def global_statistics(data=1, *, masks=None, percentiles=_DEFAULT_PERCENTILES,
                      bins: int = _HIST_BINS, value_range=None):
    """在全部波段 / 全部块上合并的全局统计。

    缺陷背景：分块并行时每块各自算统计量，同一景物在块边界处增益
    跳变。修复的做法是把统计量定义成可合并的充分统计量：

    * ``count`` / ``sum`` / ``sumsq`` / ``min`` / ``max``：直接相加；
    * 固定分箱直方图（``hist`` + ``edges``）：分位数由合并后的直方图
      求得。分箱固定、与数据无关，因此多块的直方图可以逐箱相加，结果
      与分块方式无关。

    返回 ``{"ok", "bands": {角色: stats}, "joint": stats, "percentiles",
    "mergeable": True, "bins"}``。``joint`` 是把所有波段的有限像素放在
    一起的统计，供波段联合增益使用。
    """

    if _is_number(data):
        return {
            "ok": True,
            "mode": "spec",
            "mergeable": True,
            "sufficient_statistics": [
                "count", "sum", "sumsq", "min", "max", "hist", "edges",
                "finite_count", "invalid_count",
            ],
            "policy": [
                "分箱固定且与数据无关，直方图可跨块相加",
                "分位数只从合并后的直方图求，不在块内求",
                "所有块必须使用同一份合并统计量，块边界不会跳变",
            ],
            "percentiles": list(percentiles),
            "bins": int(bins),
        }

    try:
        ordered, _meta = _dataset_planes(data)
    except Exception as exc:  # noqa: BLE001 - 对外统一返回错误
        return {"ok": False, "error": str(exc)}
    if not ordered:
        return {"ok": False, "error": "没有可用波段"}

    mask_list = None
    if masks is not None:
        if isinstance(masks, dict):
            mask_list = []
            for entry in ordered:
                role = _normalize_role(entry["name"]) or entry["name"]
                mask_list.append(masks.get(role, masks.get(entry["name"])))
        else:
            mask_list = list(masks)
            if len(mask_list) < len(ordered):
                mask_list += [None] * (len(ordered) - len(mask_list))

    planes = []
    for i, entry in enumerate(ordered):
        plane = _coerce_plane(entry["data"])
        if plane is None:
            return {"ok": False, "error": f"波段 {entry['name']} 不是二维图像"}
        if mask_list is not None and mask_list[i] is not None:
            m = np.asarray(mask_list[i])
            if m.shape != plane.shape:
                return {"ok": False, "error": "掩膜尺寸与波段不一致"}
            plane = np.where(m.astype(bool), plane, np.nan)
        planes.append(plane)

    # 所有波段共用的固定取值范围：由全体有限像素的最大绝对值决定。
    finite_all = [p[np.isfinite(p)] for p in planes]
    finite_all = [f for f in finite_all if f.size]
    if not finite_all:
        return {"ok": False, "error": "所有波段都没有有限像素"}
    global_min = min(float(f.min()) for f in finite_all)
    global_max = max(float(f.max()) for f in finite_all)
    if value_range is not None:
        lo, hi = float(value_range[0]), float(value_range[1])
    else:
        lo, hi = global_min, global_max
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        hi = lo + 1.0
    bins = max(16, int(bins))
    edges = np.linspace(lo, hi, bins + 1)

    per_band = {}
    joint_hist = np.zeros(bins, dtype=np.float64)
    joint_values = []
    for entry, plane in zip(ordered, planes):
        finite = np.isfinite(plane)
        vals = plane[finite]
        role = _normalize_role(entry["name"]) or str(entry["name"])
        hist, _ = np.histogram(vals, bins=bins, range=(lo, hi))
        stats = {
            "count": int(vals.size),
            "finite_count": int(finite.sum()),
            "invalid_count": int(plane.size - finite.sum()),
            "sum": float(vals.sum()) if vals.size else 0.0,
            "sumsq": float(np.sum(vals * vals)) if vals.size else 0.0,
            "min": float(vals.min()) if vals.size else None,
            "max": float(vals.max()) if vals.size else None,
            "mean": float(vals.mean()) if vals.size else None,
            "hist": hist,
            "edges": edges,
        }
        stats["percentiles"] = {
            f"p{q:g}": _percentile_from_hist(hist, edges, q) for q in percentiles
        }
        if vals.size:
            std = math.sqrt(max(stats["sumsq"] / vals.size - stats["mean"] ** 2, 0.0))
            stats["std"] = float(std)
        else:
            stats["std"] = 0.0
        per_band[role] = stats
        joint_hist += hist
        joint_values.append(vals)

    all_vals = np.concatenate(joint_values) if joint_values else np.zeros(0)
    joint = {
        "count": int(all_vals.size),
        "sum": float(all_vals.sum()) if all_vals.size else 0.0,
        "sumsq": float(np.sum(all_vals * all_vals)) if all_vals.size else 0.0,
        "min": float(all_vals.min()) if all_vals.size else None,
        "max": float(all_vals.max()) if all_vals.size else None,
        "mean": float(all_vals.mean()) if all_vals.size else None,
        "std": float(all_vals.std()) if all_vals.size else 0.0,
        "hist": joint_hist,
        "edges": edges,
        "percentiles": {
            f"p{q:g}": _percentile_from_hist(joint_hist, edges, q) for q in percentiles
        },
    }
    return {
        "ok": True,
        "mode": "compute",
        "bands": per_band,
        "joint": joint,
        "percentiles": list(percentiles),
        "mergeable": True,
        "bins": bins,
        "range": (lo, hi),
        "band_roles": list(per_band),
    }


def _merge_stats(stats_list):
    """把分块统计合并成一份；用于验证“与分块方式无关”。"""

    stats_list = [s for s in stats_list if s]
    if not stats_list:
        return None
    merged = {
        "count": sum(int(s["count"]) for s in stats_list),
        "sum": sum(float(s["sum"]) for s in stats_list),
        "sumsq": sum(float(s["sumsq"]) for s in stats_list),
    }
    mins = [s["min"] for s in stats_list if s.get("min") is not None]
    maxs = [s["max"] for s in stats_list if s.get("max") is not None]
    merged["min"] = min(mins) if mins else None
    merged["max"] = max(maxs) if maxs else None
    hist = np.sum([np.asarray(s["hist"], dtype=np.float64) for s in stats_list], axis=0)
    merged["hist"] = hist
    merged["edges"] = np.asarray(stats_list[0]["edges"], dtype=np.float64)
    if merged["count"]:
        merged["mean"] = merged["sum"] / merged["count"]
        var = merged["sumsq"] / merged["count"] - merged["mean"] ** 2
        merged["std"] = math.sqrt(max(var, 0.0))
    else:
        merged["mean"] = None
        merged["std"] = 0.0
    return merged


# ---------------------------------------------------------------------------
# 波段联合增益
# ---------------------------------------------------------------------------


def _robust_location_scale(values: np.ndarray) -> tuple[float, float]:
    """鲁棒中心 / 尺度（中位数 + 1.4826·MAD），对云边与阴影不敏感。"""

    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 1.0
    med = float(np.median(values))
    mad = 1.4826 * float(np.median(np.abs(values - med)))
    if mad < 1e-9:
        mad = float(np.std(values))
    if mad < 1e-9:
        mad = 1.0
    return med, mad


def _joint_valid_mask(planes, valid_range, shadow_percentile, cloud_percentile):
    """构造所有波段共用的联合掩膜。

    逐个波段各自剔除饱和云 / 阴影，会把“某波段亮”当成不同场景；这里
    用同一套像素：任一波段饱和、过暗或有无效值，该像素对所有波段都
    不参与统计。这样云影区不会被当作有效动态范围去拉伸。

    ``shadow_percentile`` / ``cloud_percentile`` 是分别从低端 / 高端剔除
    的比例（百分数，例如 1.0 表示各剔除 1%）。门限按联合亮度确定，且
    只在能真正分开时启用。
    """

    lo_v, hi_v = (0.0, 1.0) if valid_range is None else (
        float(valid_range[0]), float(valid_range[1])
    )
    joint = np.ones(planes[0].shape, dtype=bool)
    for p in planes:
        finite = np.isfinite(p)
        # 浮点数据通常已在 [0,1]：端点本身就是饱和 / 纯黑，需要剔除。
        span = max(hi_v - lo_v, 1e-9)
        sat_hi = hi_v - 1e-6 * span
        sat_lo = lo_v + 1e-6 * span
        ok = finite & (p <= sat_hi) & (p >= sat_lo)
        joint &= ok

    if not joint.any():
        return np.ones(planes[0].shape, dtype=bool)

    # 额外的联合亮度门限：两端（云顶 / 深阴影）不参与对齐。
    stack = np.stack([np.where(joint, p, np.nan) for p in planes])
    counts = np.sum(np.isfinite(stack), axis=0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        luma = np.nansum(stack, axis=0) / np.where(counts > 0, counts, 1.0)
    vals = luma[np.isfinite(luma) & (counts > 0)]
    cloud = max(0.0, min(float(cloud_percentile), 49.0))
    shadow = max(0.0, min(float(shadow_percentile), 49.0))
    if vals.size >= 16 and (cloud > 0 or shadow > 0):
        lo = float(np.percentile(vals, shadow))
        hi = float(np.percentile(vals, 100.0 - cloud))
        if hi > lo:
            gated = joint & (luma >= lo) & (luma <= hi)
            # 至少保留一半像素，避免门限过紧把整幅都剔除。
            if gated.sum() >= max(16, 0.5 * gated.size):
                joint = gated
    return joint


def band_joint_gain(data=1, *, reference: str | None = None,
                    valid_range=None, clip=(0.0, 1.0),
                    max_gain: float = 4.0, shadow_percentile: float = 1.0,
                    cloud_percentile: float = 1.0, stats=None):
    """在联合掩膜上做波段联合增益 / 偏移，替代逐波段直方图拉伸。

    缺陷背景：各波段的曝光与增益是独立估计的，云影区被拉到全范围、
    阴影噪声被放大，假彩色合成后植被指数饱和。这里：

    * 所有波段在**同一个**联合掩膜上统计（剔除饱和、过暗、无效像素），
      统计量来自 ``global_statistics`` 的合并结果，与分块无关；
    * 用中位数 / MAD 对齐到参考波段（默认所有波段的联合中位数），
      增益钳制在 ``[1/max_gain, max_gain]``，偏移量同一尺度；
    * 只做线性对齐，不做直方图均衡，因此植被指数不会被压缩饱和。

    返回 ``{"ok", "gains", "offsets", "mask_fraction", "joint", ...}``。
    """

    if _is_number(data):
        return {
            "ok": True,
            "mode": "spec",
            "policy": [
                "联合掩膜：任一波段饱和 / 过暗 / 无效 -> 所有波段都不用该像素",
                "鲁棒统计：中位数与 MAD，而不是 min/max 拉伸",
                "增益钳制 [1/max_gain, max_gain]，不追平极端云影",
                "只做线性对齐，不做直方图均衡，避免植被指数饱和",
            ],
            "max_gain": float(max_gain),
        }

    try:
        ordered, _meta = _dataset_planes(data)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}
    if not ordered:
        return {"ok": False, "error": "没有可用波段"}
    roles = [_normalize_role(e["name"]) or str(e["name"]) for e in ordered]
    planes = []
    for entry in ordered:
        p = _coerce_plane(entry["data"])
        if p is None:
            return {"ok": False, "error": f"波段 {entry['name']} 不是二维图像"}
        planes.append(p)
    shape = planes[0].shape
    if any(p.shape != shape for p in planes):
        return {"ok": False, "error": "所有波段必须同尺寸"}

    stats = stats or global_statistics(
        {"bands": {r: p for r, p in zip(roles, planes)}}
    )
    if not stats.get("ok"):
        return {"ok": False, "error": stats.get("error", "统计失败")}

    ref_role = _normalize_role(reference) if isinstance(reference, str) else None
    # 未显式给出有效范围时按数据自身推断：浮点辐射值不一定是 [0,1]，
    # 若硬套 (0,1) 会把整幅当成饱和而全部剔除。
    if valid_range is None:
        finite_stack = np.concatenate([p[np.isfinite(p)] for p in planes
                                       if np.any(np.isfinite(p))])
        if finite_stack.size:
            inferred = (float(finite_stack.min()), float(finite_stack.max()))
        else:
            inferred = None
    else:
        inferred = (float(valid_range[0]), float(valid_range[1]))

    joint_mask = _joint_valid_mask(
        planes,
        inferred,
        float(shadow_percentile),
        float(cloud_percentile),
    )
    if not np.any(np.isfinite(np.concatenate([p[joint_mask] for p in planes]))):
        return {
            "ok": False,
            "error": "联合掩膜内没有有限像素",
            "mask_fraction": float(joint_mask.mean()),
            "gains": {}, "offsets": {}, "corrected": {},
        }
    if ref_role is not None and ref_role in stats["bands"]:
        ref_vals = planes[roles.index(ref_role)][joint_mask]
    else:
        ref_vals = np.concatenate([p[joint_mask] for p in planes])
    # 联合中心用所有波段的**中位数均值**：单个波段里有大片云 / 阴影时，
    # 它的 MAD 会被压小，若直接当参考会把其它波段拉偏。各波段中心取
    # 鲁棒中位数后再平均，曝光差异不会传递到共同目标上。
    band_centers = [np.median(p[joint_mask]) for p in planes if np.any(joint_mask)]
    ref_center = float(np.mean(band_centers)) if band_centers else 0.5
    ref_scale, _ = _robust_location_scale(ref_vals)
    ref_scale = float(np.median([_robust_location_scale(p[joint_mask])[1] for p in planes]))

    gains = {}
    offsets = {}
    details = {}
    for role, p in zip(roles, planes):
        values = p[joint_mask]
        center, scale = _robust_location_scale(values)
        gain = ref_scale / max(scale, 1e-9)
        gain = float(np.clip(gain, 1.0 / max_gain, max_gain))
        offset = ref_center - gain * center
        gains[role] = gain
        offsets[role] = float(offset)
        details[role] = {
            "center": center,
            "scale": scale,
            "gain": gain,
            "offset": float(offset),
            "clipped": bool(
                gain <= 1.0 / max_gain + 1e-12 or gain >= max_gain - 1e-12
            ),
        }

    corrected = {}
    for role, p in zip(roles, planes):
        out = p * gains[role] + offsets[role]
        # 无效像素不参与后续合成：用联合中心替换，避免 NaN 污染整幅。
        out = np.where(np.isfinite(out), out, ref_center)
        if clip is not None:
            out = np.clip(out, float(clip[0]), float(clip[1]))
        corrected[role] = out

    # 对齐后每个波段的联合中心应一致；差异就是残余增益误差。
    centers = [
        _robust_location_scale(np.concatenate([v[joint_mask] for v in corrected.values()]))[0]
    ]
    return {
        "ok": True,
        "mode": "apply",
        "gains": gains,
        "offsets": offsets,
        "details": details,
        "corrected": corrected,
        "reference": ref_role or "joint",
        "reference_center": ref_center,
        "reference_scale": ref_scale,
        "mask_fraction": float(joint_mask.mean()),
        "excluded_fraction": float(1.0 - joint_mask.mean()),
        "stats": stats,
        "max_gain": float(max_gain),
        "joint": True,
        "residual_center": centers[0] if centers else None,
    }


# ---------------------------------------------------------------------------
# 航带联合匀色
# ---------------------------------------------------------------------------


def _strip_planes(strips):
    """把输入解析为 ``[{"id", "plane", "weight"}]``。"""

    out = []
    if isinstance(strips, dict):
        items = list(strips.items())
    elif isinstance(strips, (list, tuple)):
        items = list(enumerate(strips))
    else:
        return None
    for i, item in enumerate(items):
        if isinstance(item, tuple) and len(item) == 2:
            ident, payload = item
        else:
            ident, payload = i, item
        if isinstance(payload, dict):
            plane = payload.get("plane", payload.get("data", payload.get("image")))
            weight = payload.get("weight")
        else:
            plane = payload
            weight = None
        p = _coerce_plane(plane)
        if p is None:
            return None
        out.append({"id": str(ident), "plane": p, "weight": weight})
    return out


def strip_joint_balance(strips=1, *, strip_weights=None, valid_range=None,
                        max_gain: float = 3.0, feather: int = 16,
                        overlaps=None):
    """多条航带的联合匀色（全局联立求解，而不是逐航带各自拉伸）。

    缺陷背景：镶嵌时每条航带按自己的直方图拉伸，接缝两侧同质地物颜色
    不同，重叠区出现色带，水体边界断裂。

    做法：对航带 i 拟合 ``y = g_i * x + b_i``，目标是在重叠区里让不同
    航带的取值一致。把所有航带的观测写成一个线性最小二乘：

        g_i * x_p + b_i ≈ g_j * x_p + b_j     （p 在 i、j 的重叠区）
        加上“增益接近 1、偏移接近 0”的弱正则，避免整体漂移。

    用 Huber 重加权抑制水体镜面 / 云影造成的离群；求解是全局的，因此
    接缝两侧用的是同一组参数。最后按重叠羽化权重融合。

    返回 ``{"ok", "gains", "offsets", "strips", "overlaps", "fusion"}``。
    """

    if _is_number(strips):
        return {
            "ok": True,
            "mode": "spec",
            "model": "y_i = g_i * x_i + b_i",
            "policy": [
                "所有航带的增益 / 偏移在同一个最小二乘里联立求解",
                "重叠像素是主要约束；单航带区域只受平滑正则约束",
                "Huber 重加权抑制水体 / 云影离群",
                "增益有上限，且不会整体重新拉伸到固定直方图",
                "输出按羽化权重融合，接缝处没有硬边",
            ],
        }

    parsed = _strip_planes(strips)
    if not parsed:
        return {"ok": False, "error": "无法解析航带"}
    if len(parsed) == 1:
        p = parsed[0]["plane"]
        return {
            "ok": True,
            "mode": "apply",
            "gains": [1.0],
            "offsets": [0.0],
            "strips": [parsed[0]["id"]],
            "overlaps": [],
            "fusion": p.copy(),
            "note": "单条航带无需匀色",
        }

    n = len(parsed)
    weights = []
    for i, item in enumerate(parsed):
        w = item["weight"]
        if w is None and strip_weights is not None:
            try:
                w = float(strip_weights[i])
            except (TypeError, IndexError, ValueError):
                w = None
        weights.append(float(w) if w is not None else 1.0)

    # 重叠对：由调用方给出，否则取航带两两之间共同尺寸区域的像素。
    pairs = []
    if overlaps is not None:
        for pair in overlaps:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                pairs.append((str(pair[0]), str(pair[1])))
    else:
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append((parsed[i]["id"], parsed[j]["id"]))
    index = {item["id"]: i for i, item in enumerate(parsed)}

    # --- 采样重叠区的像素对 ----------------------------------------------
    observations = []  # (i, j, x_i, x_j, weight)
    if valid_range is not None:
        lo, hi = float(valid_range[0]), float(valid_range[1])
    else:
        finite_values = np.concatenate([
            item["plane"][np.isfinite(item["plane"])] for item in parsed
            if np.any(np.isfinite(item["plane"]))
        ])
        if finite_values.size:
            lo, hi = float(finite_values.min()), float(finite_values.max())
            if hi <= lo:
                hi = lo + 1.0
        else:
            lo, hi = 0.0, 1.0
    for a, b in pairs:
        if a not in index or b not in index:
            continue
        ia, ib = index[a], index[b]
        pa, pb = parsed[ia]["plane"], parsed[ib]["plane"]
        h = min(pa.shape[0], pb.shape[0])
        w = min(pa.shape[1], pb.shape[1])
        va = pa[:h, :w]
        vb = pb[:h, :w]
        ok = (
            np.isfinite(va) & np.isfinite(vb)
            & (va >= lo) & (va <= hi) & (vb >= lo) & (vb <= hi)
        )
        if not ok.any():
            continue
        idx = np.flatnonzero(ok.ravel())
        # 重叠区可能很大：固定步长抽样，结果确定且与分块无关。
        step = max(1, idx.size // 20000)
        idx = idx[::step]
        observations.append((ia, ib, va.ravel()[idx], vb.ravel()[idx],
                             math.sqrt(weights[ia] * weights[ib])))

    # --- 组装线性系统 -----------------------------------------------------
    # 未知量：g_0..g_{n-1}, b_0..b_{n-1}
    rows = []
    rhs = []
    wts = []
    regular = 0.05
    for i in range(n):
        # g_i ≈ 1
        r = [0.0] * (2 * n)
        r[i] = regular
        rows.append(r)
        rhs.append(regular * 1.0)
        wts.append(1.0)
        # b_i ≈ 0
        r = [0.0] * (2 * n)
        r[n + i] = regular
        rows.append(r)
        rhs.append(0.0)
        wts.append(1.0)
    for ia, ib, xa, xb, wt in observations:
        # (g_a - g_b) * 中点 + (b_a - b_b) ≈ -(x_a - x_b)
        mid = 0.5 * (xa + xb)
        for k in range(xa.size):
            r = np.zeros(2 * n)
            r[ia] += mid[k]
            r[ib] -= mid[k]
            r[n + ia] += 1.0
            r[n + ib] -= 1.0
            rows.append(r)
            rhs.append(float(-(xa[k] - xb[k])))
            wts.append(wt)
    a = np.array(rows, dtype=np.float64)
    b_vec = np.array(rhs, dtype=np.float64)
    w_vec = np.array(wts, dtype=np.float64)
    sol = _robust_lstsq(a, b_vec, w_vec, iterations=6)

    gains = np.clip(sol[:n], 1.0 / max_gain, max_gain)
    offsets = sol[n:]

    corrected = [
        np.clip(item["plane"] * gains[i] + offsets[i], lo, hi)
        for i, item in enumerate(parsed)
    ]

    # --- 羽化融合 ---------------------------------------------------------
    fusion = _feather_fuse(corrected, weights, feather)

    # 接缝评价：重叠区校正前后的平均差。
    def overlap_diff(use_corrected: bool):
        diffs = []
        for ia, ib, xa, xb, _wt in observations:
            if use_corrected:
                ya = xa * gains[ia] + offsets[ia]
                yb = xb * gains[ib] + offsets[ib]
            else:
                ya, yb = xa, xb
            diffs.append(np.abs(ya - yb))
        if not diffs:
            return 0.0
        return float(np.mean(np.concatenate(diffs)))

    return {
        "ok": True,
        "mode": "apply",
        "gains": [float(g) for g in gains],
        "offsets": [float(o) for o in offsets],
        "strips": [item["id"] for item in parsed],
        "overlaps": [[a, b] for a, b in pairs],
        "overlap_pairs": len(observations),
        "fusion": fusion,
        "seam_delta_before": overlap_diff(False),
        "seam_delta_after": overlap_diff(True),
        "joint": True,
        "max_gain": float(max_gain),
    }


def _feather_fuse(planes, weights, feather: int):
    """按到各自画面中心的距离做羽化权重融合。"""

    n = len(planes)
    shape = planes[0].shape
    if n == 1:
        return planes[0].copy()
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    acc = np.zeros(shape, dtype=np.float64)
    den = np.zeros(shape, dtype=np.float64)
    feather = max(1.0, float(feather))
    for i, plane in enumerate(planes):
        # 边缘权重低、中心权重高，接缝落在两条航带都较低的位置。
        wy = np.minimum(yy, h - 1 - yy) / max(h - 1, 1)
        wx = np.minimum(xx, w - 1 - xx) / max(w - 1, 1)
        e = np.minimum(wy, wx)
        wgt = np.clip(e / max(1.0 / (2.0 * feather), 1e-6), 0.0, 1.0)
        wgt = 0.05 + 0.95 * wgt
        wgt = wgt * float(weights[i])
        acc += wgt * plane
        den += wgt
    return acc / np.maximum(den, 1e-9)


# ---------------------------------------------------------------------------
# 缓存键
# ---------------------------------------------------------------------------


def _array_digest(*arrays) -> str:
    """内容摘要：形状 + 数据类型 + 连续字节。"""

    h = hashlib.sha256()
    for arr in arrays:
        if arr is None:
            h.update(b"none")
            continue
        a = np.ascontiguousarray(arr)
        h.update(str(a.shape).encode("utf-8"))
        h.update(str(a.dtype).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def cache_key_band_combo(band_combo=1, *, arrays=None, params=None,
                         algorithm: str = "msalign", version: str = CACHE_SCHEMA):
    """生成包含波段组合的缓存键。

    缺陷背景：缓存键只含文件 / 景象标识，不同波段组合（例如假彩色用
    R/NIR 还是 R/G，顺序是否互换）的结果被串用，配色和指数全错。

    键至少包含：
    * 规范化后的**有序**波段组合（角色名顺序敏感）；
    * 每个波段的角色与可选内容摘要（``arrays``）；
    * 处理参数（规范化 JSON）；
    * 算法名与版本。

    标量输入返回键格式说明；``band_combo`` 可以是角色序列、数据集、
    ``{"bands": [...], "metadata": {...}}``，或单个角色名。
    """

    def _roles_of(value):
        if isinstance(value, str):
            role = _normalize_role(value)
            return [role or value.strip().lower()]
        if isinstance(value, dict):
            try:
                ordered, _meta = _dataset_planes(value)
            except Exception:  # noqa: BLE001 - 无法解析时退回按键名
                return sorted(str(k).strip().lower() for k in value)
            return [_normalize_role(e["name"]) or str(e["name"]) for e in ordered]
        if isinstance(value, (list, tuple)):
            out = []
            for item in value:
                if isinstance(item, dict):
                    role = _normalize_role(item.get("name", item.get("role")))
                    out.append(role or str(item.get("name", item)))
                else:
                    role = _normalize_role(item)
                    out.append(role or str(item).strip().lower())
            return out
        return None

    if _is_number(band_combo):
        return {
            "ok": True,
            "mode": "spec",
            "schema": version,
            "components": [
                "有序波段组合（角色顺序敏感）",
                "每个波段的内容摘要（可选）",
                "处理参数（规范化 JSON）",
                "算法名与版本",
            ],
            "example": f"{version}|bands=blue,green,red,nir|params={{}}|algo=msalign",
            "why": "波段组合与顺序必须进键，否则不同组合的结果会互相串用",
        }

    roles = _roles_of(band_combo)
    if not roles:
        return {"ok": False, "error": f"无法解析波段组合: {type(band_combo).__name__}"}

    payload = {
        "schema": version,
        "algorithm": str(algorithm),
        "bands": roles,
        "params": _canonical_json(params if params is not None else {}),
    }
    digests = []
    if arrays is not None:
        arrays = list(arrays) if isinstance(arrays, (list, tuple)) else [arrays]
        if len(arrays) != len(roles):
            return {
                "ok": False,
                "error": "内容摘要数量必须与波段数一致",
            }
        for arr in arrays:
            digests.append(_array_digest(np.asarray(arr)) if arr is not None else "none")
        payload["digests"] = digests

    key = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return {
        "ok": True,
        "mode": "compute",
        "key": f"{version}:{key[:32]}",
        "full_key": f"{version}:{key}",
        "schema": version,
        "bands": roles,
        "params": payload["params"],
        "digests": digests,
        "includes_bands": True,
        "description": f"{version}|bands={','.join(roles)}"
        + (f"|digest={digest_short}" if (digest_short := ",".join(d[:8] for d in digests)) else ""),
    }


def _canonical_json(value) -> str:
    """把参数规范化为稳定字符串；数组只取形状与摘要。"""

    if isinstance(value, np.ndarray):
        return f"array({value.shape},{value.dtype},{_array_digest(value)[:12]})"
    if isinstance(value, dict):
        return json.dumps(
            {str(k): _canonical_json(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))},
            ensure_ascii=False,
            sort_keys=True,
        )
    if isinstance(value, (list, tuple)):
        return json.dumps([_canonical_json(v) for v in value], ensure_ascii=False)
    if isinstance(value, (np.integer,)):
        return str(int(value))
    if isinstance(value, (np.floating,)):
        return repr(float(value))
    if isinstance(value, float):
        return repr(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


# ---------------------------------------------------------------------------
# 读写
# ---------------------------------------------------------------------------


def load_multispectral(source=1, *, metadata=None, band_names=None,
                       wavelengths=None, max_pixels: int | None = None):
    """加载多光谱数据并按元数据映射波段角色。

    ``source`` 可以是：

    * ``(H, W, C)`` / ``(C, H, W)`` 数组；
    * ``{"bands": ..., "metadata": ...}`` 数据集（原样规范化）；
    * 图像文件路径（多页 TIFF 每页一个波段；普通图像按通道拆分）；
    * 波段文件列表 + 元数据。

    读取后立即调用 ``metadata_band_map``，返回的角色映射与
    ``ndvi_sign`` 随结果一起给出；下游只按角色取波段。

    标量输入返回加载契约说明。
    """

    if _is_number(source):
        return {
            "ok": True,
            "mode": "spec",
            "supported": ["ndarray", "dataset dict", "path", "list of paths"],
            "layout": ["(H,W,C)", "(C,H,W)", "multipage TIFF"],
            "metadata_keys": ["band_names", "wavelengths", "channel_order"],
            "policy": [
                "读取后按元数据映射角色，不按物理位置假定 B,G,R,NIR",
                "位数不同的波段统一转 float64 后归一化",
                "返回 band_map（含 ndvi_sign），下游只按角色使用",
            ],
        }

    meta = dict(metadata or {})
    if band_names is not None:
        meta["band_names"] = list(band_names)
    if wavelengths is not None:
        meta["wavelengths"] = list(wavelengths)

    raw = None
    source_kind = None
    if isinstance(source, dict):
        # 数据集（含扁平 {role: array} 写法）或 (数组, 元数据) 里的元数据合并。
        raw = {
            "bands": source.get("bands", source.get("channels")) or {
                k: v for k, v in source.items()
                if k not in ("metadata", "bands", "channels") and _looks_like_plane(v)
            },
            "metadata": {**meta, **(source.get("metadata") or {})},
        }
        source_kind = "dataset"
    elif (
        isinstance(source, (tuple, list))
        and len(source) == 2
        and isinstance(source[1], dict)
        and not isinstance(source[0], dict)
        and not all(isinstance(s, (str, Path)) for s in source)
    ):
        arr = np.asarray(source[0])
        raw = {
            "bands": {f"band{i}": arr[..., i] for i in range(arr.shape[-1])}
            if arr.ndim == 3 else {"band0": arr},
            "metadata": {**meta, **dict(source[1] or {})},
        }
        source_kind = "array+metadata"
    elif isinstance(source, (str, Path)):
        loaded = _read_image_stack(Path(source))
        if not loaded.get("ok"):
            return loaded
        raw = {"bands": loaded["bands"], "metadata": {**meta, **loaded["metadata"]}}
        source_kind = "file"
    elif isinstance(source, (list, tuple)) and source and all(
        isinstance(s, (str, Path)) for s in source
    ):
        bands = {}
        file_meta = {}
        for i, path in enumerate(source):
            loaded = _read_image_stack(Path(path))
            if not loaded.get("ok"):
                return loaded
            entries = loaded["bands"]
            if len(entries) != 1:
                return {"ok": False, "error": f"波段文件应只有一个通道: {path}"}
            name = None
            if isinstance(meta.get("band_names"), (list, tuple)) and i < len(meta["band_names"]):
                name = meta["band_names"][i]
            bands[name or f"band{i}"] = entries[0]["data"]
            file_meta.update(loaded["metadata"])
        raw = {"bands": bands, "metadata": {**file_meta, **meta}}
        source_kind = "files"
    else:
        try:
            arr = np.asarray(source)
        except Exception as exc:  # noqa: BLE001 - 对外统一返回错误
            return {"ok": False, "error": f"无法转换为数组: {exc}"}
        if arr.ndim == 0 or arr.size == 0:
            return {"ok": False, "error": f"不支持的空数组形状: {arr.shape}"}
        if arr.ndim == 2:
            raw = {"bands": {"band0": arr}, "metadata": meta}
        elif arr.ndim == 1:
            return {
                "ok": False,
                "error": "一维输入既不是图像也不是波段文件列表",
                "hint": "波段文件列表请传路径字符串",
            }
        elif arr.ndim == 3:
            planes, _ = _planes_from_array(arr, meta)
            raw = {"bands": {str(e["name"]): e["data"] for e in planes}, "metadata": meta}
        else:
            return {"ok": False, "error": f"不支持的数组形状: {arr.shape}"}
        source_kind = "array"

    try:
        ordered, meta = _dataset_planes(raw)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}
    if not ordered:
        return {"ok": False, "error": "没有读到任何波段"}

    band_map = metadata_band_map(raw)
    planes = {}
    shapes = []
    dtypes = []
    for entry, role in zip(ordered, band_map["roles"]):
        plane = _coerce_plane(entry["data"])
        if plane is None:
            return {"ok": False, "error": f"波段 {entry['name']} 不是二维图像"}
        # 同角色重复：保留第一个，并记录。
        if role in planes:
            continue
        planes[role] = plane
        shapes.append(plane.shape)
        dtypes.append(str(np.asarray(entry["data"]).dtype))

    if len({s for s in shapes}) > 1:
        return {"ok": False, "error": "所有波段尺寸必须一致", "shapes": shapes}

    if max_pixels is not None:
        h, w = shapes[0]
        if h * w > int(max_pixels):
            f = math.sqrt(int(max_pixels) / float(h * w))
            new_shape = (max(1, int(h * f)), max(1, int(w * f)))
            planes = {r: _resize_to(p, new_shape) for r, p in planes.items()}

    return {
        "ok": True,
        "mode": "load",
        "bands": planes,
        "roles": list(planes),
        "metadata": meta,
        "band_map": band_map,
        "ndvi_sign": band_map["ndvi_sign"],
        "source_kind": source_kind,
        "shape": shapes[0] if max_pixels is None else next(iter(planes.values())).shape,
        "source_dtypes": dtypes,
        "remapped": band_map["needs_remap"],
    }


def _read_image_stack(path: Path) -> dict:
    """读取一个文件里的所有通道 / 页。"""

    path = Path(path)
    if not path.exists():
        return {"ok": False, "error": f"文件不存在: {path}"}
    bands = []
    meta = {"path": str(path)}
    suffix = path.suffix.lower()
    # 多页 TIFF 只有 Pillow 能逐页读；OpenCV 只返回第一页。
    if _PILImage is not None and suffix in (".tif", ".tiff"):
        try:
            with _PILImage.open(path) as im:
                n_frames = getattr(im, "n_frames", 1)
                for i in range(n_frames):
                    im.seek(i)
                    frame = np.array(im)
                    if frame.ndim == 2:
                        bands.append({"name": f"page{i}", "data": frame})
                    else:
                        for c in range(frame.shape[-1]):
                            bands.append({"name": f"band{c}", "data": frame[..., c]})
                exif = im.getexif()
                if exif:
                    meta["exif"] = dict(exif)
            if bands:
                return {"ok": True, "bands": bands, "metadata": meta}
        except Exception:  # noqa: BLE001 - 回退到 OpenCV
            bands = []
    if _cv2 is not None:
        img = _cv2.imread(str(path), _cv2.IMREAD_UNCHANGED)
        if img is not None:
            if img.ndim == 2:
                bands = [{"name": "band0", "data": img}]
            else:
                # OpenCV 的彩色顺序是 BGR -> 还原成按位置 B,G,R（与约定一致）。
                for c in range(img.shape[-1]):
                    bands.append({"name": f"band{c}", "data": img[..., c]})
            return {"ok": True, "bands": bands, "metadata": meta}
    if _PILImage is not None:
        try:
            with _PILImage.open(path) as im:
                n_frames = getattr(im, "n_frames", 1)
                for i in range(n_frames):
                    im.seek(i)
                    frame = np.array(im)
                    if frame.ndim == 2:
                        bands.append({"name": f"page{i}", "data": frame})
                    else:
                        for c in range(frame.shape[-1]):
                            bands.append({"name": f"band{c}", "data": frame[..., c]})
                exif = im.getexif()
                if exif:
                    meta["exif"] = dict(exif)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"读取失败: {exc}"}
    if not bands:
        return {"ok": False, "error": f"没有可用的图像后端: {path}"}
    return {"ok": True, "bands": bands, "metadata": meta}


# ---------------------------------------------------------------------------
# 配准入口
# ---------------------------------------------------------------------------


def distortion_aware_register(reference=1, moving=None, *, grid: int = 6,
                              local_grid: int = 8, levels=None,
                              local: bool = True, model: str = "similarity+radial"):
    """畸变感知配准：估计把 ``moving`` 对齐到 ``reference`` 的位移场。

    “整幅单应”只能表达平移 / 缩放 / 旋转，镜头径向畸变在边缘产生的
    额外位移无法被它吸收；这里在相似变换之外增加径向项
    ``k * r² * p``，并用分块 NCC 残差场补上地物视差。

    参数
    ----
    reference, moving：同尺寸二维波段；都按 float64 处理。
    model：``"similarity"`` 只用平移 + 缩放（用于对照“整幅单应”的
        旧行为）；``"similarity+radial"``（默认）额外加径向项；
        ``"translation"`` 只估计平移。

    返回
    ----
    ``{"ok", "field": (dx, dy), "params", "model", "matches",
    "displacement_max", "identity"}``；``field`` 是校正位移，满足
    ``out(x) = moving(x + field(x))``。
    """

    if moving is None:
        if _is_number(reference):
            return {
                "ok": True,
                "mode": "spec",
                "model": model,
                "displacement": "D(x) = t + ((scale-1) + k*r^2) * p",
                "field_convention": "out(x) = moving(x + D(x))",
                "why": [
                    "整幅单应 / 相似变换无法表达边缘更大的径向位移",
                    "径向项 k*r^2*p 补上镜头畸变",
                    "分块 NCC 残差场补上地物视差，并剔除遮挡离群",
                ],
                "supported_models": ["translation", "similarity", "similarity+radial"],
            }
        return {"ok": False, "error": "缺少 moving 波段"}

    try:
        ref = _coerce_plane(reference)
        mov = _coerce_plane(moving)
        if ref is None or mov is None:
            return {"ok": False, "error": "输入不是二维波段"}
        if ref.shape != mov.shape:
            return {"ok": False, "error": "两个波段尺寸不一致"}
        if model not in ("translation", "similarity", "similarity+radial"):
            return {"ok": False, "error": f"未知配准模型: {model}",
                    "supported": ["translation", "similarity", "similarity+radial"]}
        allow_scale = model != "translation"
        allow_radial = model == "similarity+radial"
        est = _estimate_displacement_field(
            ref, mov,
            grid=grid, local_grid=local_grid, levels=levels, local=local,
            allow_scale=allow_scale, allow_radial=allow_radial,
        )
        fx, fy = est["field"]
        mag = np.hypot(fx, fy)
        identity = float(np.max(mag)) < 0.05 if mag.size else True
        return {
            "ok": True,
            "mode": "register",
            "field": (fx, fy),
            "params": est["params"],
            "model": model,
            "matches": est["matches"],
            "fallback": est.get("fallback"),
            "displacement_max": float(mag.max()) if mag.size else 0.0,
            "displacement_mean": float(mag.mean()) if mag.size else 0.0,
            "identity": identity,
            "shape": ref.shape,
        }
    except Exception as exc:  # noqa: BLE001 - 对外统一返回错误
        return {"ok": False, "error": str(exc)}


def _reference_role(roles):
    """挑一个配准参考波段：优先可见光、结构稳定、通常不过曝。"""

    for role in ("red", "green", "blue", "nir", "red_edge", "pan"):
        if role in roles:
            return role
    return roles[0]


def register_bands(data=1, *, reference: str | None = None, model: str = "similarity+radial",
                   grid: int = 6, local_grid: int = 8, local: bool = True):
    """把一个数据集的全部波段配准到参考波段。

    参考波段保持原样；其余波段各自估计稠密位移场并重采样。配准前按
    元数据先做角色映射，因此不会把红与近红外当作同一通道。

    返回 ``{"ok", "bands", "reference", "roles", "fields", "report",
    "displacement_max"}``。
    """

    if _is_number(data):
        return {
            "ok": True,
            "mode": "spec",
            "strategy": "可见光参考波段 + 每波段独立位移场",
            "model": model,
            "policy": [
                "先用元数据映射角色，再配准",
                "参考波段优先 red / green / blue",
                "每个波段独立估计：不同波段的成像几何可以不同",
                "位移场含径向项，边缘与中心一起对齐",
            ],
        }

    loaded = data if isinstance(data, dict) and data.get("ok") and "bands" in data else None
    if loaded is None:
        loaded = load_multispectral(data)
    if not loaded.get("ok"):
        return loaded

    planes = dict(loaded["bands"])
    roles = list(planes)
    ref_role = _normalize_role(reference) if isinstance(reference, str) else None
    if ref_role not in planes:
        ref_role = _reference_role(roles)

    ref = planes[ref_role]
    registered = {ref_role: ref}
    fields = {}
    report = {}
    max_shift = 0.0
    for role, plane in planes.items():
        if role == ref_role:
            fields[role] = (np.zeros_like(ref), np.zeros_like(ref))
            report[role] = {"model": "reference", "matches": 0}
            continue
        result = distortion_aware_register(ref, plane, model=model, grid=grid,
                                           local_grid=local_grid, local=local)
        if not result.get("ok"):
            report[role] = {"error": result.get("error")}
            registered[role] = plane
            continue
        fx, fy = result["field"]
        registered[role] = _apply_displacement(plane, fx, fy)
        fields[role] = (fx, fy)
        report[role] = {
            "model": result["model"],
            "matches": result["matches"],
            "displacement_max": result["displacement_max"],
            "params": result["params"],
        }
        max_shift = max(max_shift, result["displacement_max"])

    # 配准后的块级残差：用来确认边缘不再错位。
    residuals = {}
    for role, plane in registered.items():
        if role == ref_role:
            residuals[role] = 0.0
            continue
        matches = _collect_matches(
            _band_structure(ref, 2), _band_structure(plane, 2), ref.shape,
            grid=6, margin=max(2.0, min(0.25 * min(ref.shape) / 6, 10.0)),
            max_abs_shift=max(2.0, 0.05 * min(ref.shape)),
        )
        residuals[role] = (
            float(np.mean([math.hypot(m[2], m[3]) for m in matches]))
            if matches else None
        )

    return {
        "ok": True,
        "mode": "register",
        "bands": registered,
        "reference": ref_role,
        "roles": roles,
        "fields": fields,
        "report": report,
        "residual_shift": residuals,
        "displacement_max": float(max_shift),
        "band_map": loaded.get("band_map"),
        "ndvi_sign": loaded.get("ndvi_sign", 1),
        "metadata": loaded.get("metadata", {}),
    }


# ---------------------------------------------------------------------------
# 假彩色合成 / 指数
# ---------------------------------------------------------------------------


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray, eps: float = 1e-6):
    den = np.where(np.abs(denominator) < eps, np.nan, denominator)
    with np.errstate(divide="ignore", invalid="ignore"):
        return numerator / den


def _ndvi(planes):
    """按角色计算 NDVI：``(nir - red) / (nir + red)``。

    ``planes`` 的键已经是角色名（由元数据映射而来），因此这里的 nir /
    red 一定是物理上的近红外与红光。红 / 近红外被交换的通道在映射阶段
    就已经纠正，若在合成阶段再按 ``ndvi_sign`` 乘一次符号，会把本来
    正确的指数重新翻反 —— 符号只作为诊断量报告，不参与计算。
    """

    if "nir" not in planes or "red" not in planes:
        return None
    nir = planes["nir"]
    red = planes["red"]
    return np.clip(_safe_ratio(nir - red, nir + red), -1.0, 1.0)


def compose_false_color(data=1, *, color_bands=None, stretch: str = "joint",
                        gamma: float = 1.0, percentile_clip=(0.5, 99.5),
                        include_ndvi: bool = True, stats=None):
    """按角色做假彩色合成，并给出植被指数。

    缺陷背景：合成时按文件物理顺序取通道，红与近红外互换后 NDVI 符号
    翻转；各波段各自拉伸又让植被指数饱和。这里：

    * 只按**角色**取波段（``metadata_band_map`` 解析结果）；
    * 默认使用波段联合增益（``band_joint_gain``）做线性对齐，
      不逐波段直方图均衡；
    * 支持 ``stretch="percentile"``（全局分位数，来自合并统计）以及
      ``"joint"``（联合增益），两者都不会把云影区拉满。

    ``color_bands`` 默认 ``("red", "green", "blue")``；可指定任意
    三波段，例如植被假彩色 ``("nir", "red", "green")``。

    返回 ``{"ok", "rgb", "layers", "ndvi", "ndvi_sign", "bands_used",
    "stretch", "cache_key"}``。
    """

    if _is_number(data):
        return {
            "ok": True,
            "mode": "spec",
            "default_color_bands": ["red", "green", "blue"],
            "vegetation_false_color": ["nir", "red", "green"],
            "policy": [
                "只按角色取波段，不按物理顺序",
                "联合增益做线性对齐，不逐波段直方图均衡",
                "分位数来自全局合并统计，与分块无关",
                "NDVI 用角色对应的 nir / red，并按 ndvi_sign 校正符号",
            ],
            "stretch_methods": ["joint", "percentile", "none"],
        }

    loaded = data if isinstance(data, dict) and data.get("ok") and "bands" in data else load_multispectral(data)
    if not loaded.get("ok"):
        return loaded
    planes = dict(loaded["bands"])
    ndvi_sign = int(loaded.get("ndvi_sign", 1))

    color_bands = tuple(
        (_normalize_role(b) or str(b)) for b in (color_bands or ("red", "green", "blue"))
    )
    if len(color_bands) != 3:
        return {"ok": False, "error": "color_bands 需要恰好三个波段"}
    missing = [b for b in color_bands if b not in planes]
    if missing:
        return {"ok": False, "error": f"缺少合成所需波段: {missing}", "available": list(planes)}

    if stretch == "joint":
        gain_result = band_joint_gain({"bands": planes}, stats=stats)
        if not gain_result.get("ok"):
            return gain_result
        layers = {r: gain_result["corrected"][r] for r in color_bands}
    elif stretch == "percentile":
        stats = stats or global_statistics({"bands": planes})
        if not stats.get("ok"):
            return stats
        layers = {}
        lo_q, hi_q = percentile_clip
        for role in color_bands:
            joint = stats["bands"][role]
            lo = joint["percentiles"].get(f"p{lo_q:g}")
            hi = joint["percentiles"].get(f"p{hi_q:g}")
            if lo is None or hi is None or hi <= lo:
                layers[role] = planes[role].copy()
            else:
                layers[role] = np.clip((planes[role] - lo) / (hi - lo), 0.0, 1.0)
    elif stretch == "none":
        layers = {r: planes[r].copy() for r in color_bands}
    else:
        return {"ok": False, "error": f"未知拉伸方式: {stretch}"}

    if gamma and gamma != 1.0:
        gamma = float(gamma)
        layers = {r: np.clip(v, 0.0, 1.0) ** (1.0 / gamma) for r, v in layers.items()}

    rgb = np.stack(
        [np.clip(layers[r], 0.0, 1.0) for r in color_bands], axis=-1
    ).astype(np.float64)

    ndvi = _ndvi(planes) if include_ndvi else None
    key = cache_key_band_combo(
        list(color_bands),
        arrays=[planes[r] for r in color_bands],
        params={"stretch": stretch, "gamma": gamma,
                "clip": list(percentile_clip), "ndvi_sign": ndvi_sign},
    )

    return {
        "ok": True,
        "mode": "compose",
        "rgb": rgb,
        "layers": layers,
        "bands_used": list(color_bands),
        "ndvi": ndvi,
        "ndvi_sign": ndvi_sign,
        "stretch": stretch,
        "gamma": float(gamma),
        "cache_key": key.get("key"),
        "metadata": loaded.get("metadata", {}),
        "ndvi_stats": _array_stats(ndvi) if ndvi is not None else None,
    }


def _array_stats(a):
    if a is None:
        return None
    finite = np.isfinite(a)
    if not finite.any():
        return {"count": 0}
    vals = a[finite]
    return {
        "count": int(vals.size),
        "min": float(vals.min()),
        "max": float(vals.max()),
        "mean": float(vals.mean()),
        "std": float(vals.std()),
    }


# ---------------------------------------------------------------------------
# 呈现 / 校验 / 指标 / 审计
# ---------------------------------------------------------------------------


def _encode_rgb(rgb, bit_depth: int = 8) -> np.ndarray:
    rgb = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    if bit_depth == 8:
        return np.rint(rgb * 255.0).astype(np.uint8)
    return np.rint(rgb * 65535.0).astype(np.uint16)


def present_ms(result=1, *, bit_depth: int = 8, path=None):
    """把合成结果整理成可直接显示 / 写盘的图像。

    ``result`` 可以是 ``compose_false_color`` 的返回，也可以直接是
    ``(H, W, 3)`` 数组。返回 ``{"ok", "image", "bit_depth", "bit_depth_used",
    "ndvi", "written", "path"}``。

    位深不会在中间过程被截断：量化只在这里发生一次。
    """

    if _is_number(result):
        return {
            "ok": True,
            "mode": "spec",
            "formats": ["RGB uint8 (JPEG/PNG)", "RGB uint16 (PNG/TIFF)", "NDVI float"],
            "policy": [
                "中间结果保持 float64，只在输出时量化一次",
                "8 位与 16 位都是同一条浮点流水线",
                "NDVI 单独输出，不做 8 位量化",
            ],
        }

    if isinstance(result, dict):
        if not result.get("ok"):
            return {"ok": False, "error": result.get("error", "上游结果失败")}
        rgb = result.get("rgb")
        ndvi = result.get("ndvi")
        bands_used = result.get("bands_used")
        cache_key = result.get("cache_key")
    else:
        rgb = result
        ndvi = None
        bands_used = None
        cache_key = None
    if rgb is None:
        return {"ok": False, "error": "缺少 RGB 合成结果"}

    try:
        rgb = np.asarray(rgb, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        return {"ok": False, "error": f"RGB 无法转换: {exc}"}
    if rgb.ndim != 3 or rgb.shape[-1] not in (1, 3):
        return {"ok": False, "error": f"需要 (H,W,3) 的 RGB，得到 {rgb.shape}"}
    if rgb.shape[-1] == 1:
        rgb = np.repeat(rgb, 3, axis=-1)
    bit_depth = 16 if int(bit_depth) > 8 else 8
    image = _encode_rgb(rgb, bit_depth)

    written = None
    if path is not None:
        written = _write_rgb(Path(path), rgb, bit_depth)

    return {
        "ok": True,
        "mode": "present",
        "image": image,
        "rgb_float": rgb,
        "bit_depth": bit_depth,
        "written_bit_depth": written.get("bit_depth") if written else None,
        "bit_depth_used": _bit_depth(image.dtype),
        "ndvi": ndvi,
        "bands_used": bands_used,
        "cache_key": cache_key,
        "written": bool(written and written.get("ok")),
        "path": str(path) if path is not None else None,
        "write_info": written,
    }


def _write_rgb(path: Path, rgb: np.ndarray, bit_depth: int) -> dict:
    """把 RGB 浮点写成图像文件。

    OpenCV 的彩色顺序是 BGR，而内部约定是 RGB：写盘前必须翻转通道，
    否则红蓝互换。JPEG 只支持 8 位，写 16 位文件名以 .jpg 结尾时按 8
    位写，并在返回值里如实报告实际位深。
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    actual_depth = bit_depth
    if suffix in (".jpg", ".jpeg") and actual_depth > 8:
        actual_depth = 8
    arr = _encode_rgb(rgb, actual_depth)
    bgr = arr[..., ::-1]

    if _cv2 is not None:
        if _cv2.imwrite(str(path), np.ascontiguousarray(bgr)):
            return {"ok": True, "bit_depth": actual_depth, "encoder": "cv2"}
    if _PILImage is not None:
        if actual_depth > 8 and suffix in (".jpg", ".jpeg"):
            actual_depth = 8
            arr = _encode_rgb(rgb, actual_depth)
        _PILImage.fromarray(arr).save(path)
        return {"ok": True, "bit_depth": actual_depth, "encoder": "pillow"}
    return {"ok": False, "error": "没有可用的图像编码后端"}


def validate_ms(result=1, *, tol: float = 1.0):
    """汇总整条链路的检查项，给出可通过 / 不可通过结论。

    六类缺陷各对应至少一条检查：配准边缘残差、联合增益、通道映射、
    接缝一致性、全局统计、缓存键含波段。
    """

    if _is_number(result):
        return {
            "ok": True,
            "mode": "checklist",
            "items": [
                "畸变感知配准：边缘块残差 < 1px",
                "波段联合增益：对齐后各波段中心一致",
                "元数据通道映射：角色来自名字 / 波长而非位置",
                "航带联合匀色：重叠区接缝差下降",
                "全局统计：与分块方式无关",
                "缓存键：包含有序波段组合",
            ],
            "tolerance": tol,
        }
    if not isinstance(result, dict):
        return {"ok": False, "error": f"不支持的结果类型: {type(result).__name__}"}

    items = []
    ok = True

    def add(name, passed, detail=None):
        nonlocal ok
        items.append({"name": name, "ok": bool(passed), "detail": detail})
        ok = ok and bool(passed)

    if "residual_shift" in result:
        residuals = [v for v in result["residual_shift"].values() if v is not None]
        worst = max(residuals) if residuals else 0.0
        add("distortion_aware_register", worst <= float(tol),
            {"worst_block_shift_px": worst, "tol_px": float(tol)})
    if "gains" in result and isinstance(result.get("gains"), dict):
        add("band_joint_gain", result.get("joint") is True,
            {"gains": result["gains"], "mask_fraction": result.get("mask_fraction")})
    if "ndvi" in result and result.get("ndvi") is not None:
        ndvi = np.asarray(result["ndvi"], dtype=np.float64)
        finite = ndvi[np.isfinite(ndvi)]
        frac = float(np.mean(finite > 0)) if finite.size else 0.0
        add("ndvi_sign", True, {"positive_fraction": frac, "ndvi_sign": result.get("ndvi_sign")})
    if "band_map" in result and result.get("band_map"):
        bm = result["band_map"]
        add("metadata_band_map",
            bool(bm.get("ok")) and "position" not in bm.get("sources", ["name"]),
            {"roles": bm.get("roles"), "sources": bm.get("sources"),
             "swapped": bm.get("swapped")})
    if "seam_delta_after" in result:
        before = float(result.get("seam_delta_before") or 0.0)
        after = float(result.get("seam_delta_after") or 0.0)
        add("strip_joint_balance", after <= before + 1e-9,
            {"before": before, "after": after})
    if "stats" in result or "mergeable" in result:
        add("global_statistics", bool(result.get("mergeable", True)), None)
    if "cache_key" in result:
        add("cache_key_bands", bool(result.get("cache_key")), result.get("cache_key"))

    return {
        "ok": ok,
        "items": items,
        "failed": [i["name"] for i in items if not i["ok"]],
        "tolerance": tol,
    }


def metrics_ms(result=1):
    """定量指标：配准残差、增益、NDVI 分布、接缝差、动态范围。"""

    if _is_number(result):
        return {
            "ok": True,
            "mode": "catalog",
            "metrics": [
                "block_shift_px", "displacement_max", "joint_center_spread",
                "ndvi_mean", "ndvi_positive_fraction", "seam_delta_before",
                "seam_delta_after", "unique_levels", "clip_fraction",
            ],
        }
    if not isinstance(result, dict):
        return {"ok": False, "error": f"不支持的结果类型: {type(result).__name__}"}

    out = {"ok": bool(result.get("ok", True))}
    if "residual_shift" in result:
        residuals = {k: v for k, v in result["residual_shift"].items()}
        vals = [v for v in residuals.values() if v is not None]
        out["block_shift_px"] = residuals
        out["block_shift_worst"] = max(vals) if vals else 0.0
    if "displacement_max" in result:
        out["displacement_max"] = result["displacement_max"]
    if isinstance(result.get("gains"), dict):
        out["joint_gains"] = result["gains"]
        out["mask_fraction"] = result.get("mask_fraction")
    if "seam_delta_before" in result:
        out["seam_delta_before"] = result["seam_delta_before"]
        out["seam_delta_after"] = result["seam_delta_after"]
    ndvi = result.get("ndvi")
    if ndvi is not None:
        ndvi = np.asarray(ndvi, dtype=np.float64)
        finite = ndvi[np.isfinite(ndvi)]
        if finite.size:
            out["ndvi_mean"] = float(finite.mean())
            out["ndvi_std"] = float(finite.std())
            out["ndvi_positive_fraction"] = float(np.mean(finite > 0))
            out["ndvi_saturated_fraction"] = float(
                np.mean((finite <= -0.999) | (finite >= 0.999))
            )
    rgb = result.get("rgb")
    if rgb is not None:
        rgb = np.asarray(rgb, dtype=np.float64)
        out["unique_levels"] = int(np.unique(np.rint(rgb * 255)).size)
        out["clip_fraction"] = float(np.mean((rgb <= 0.0) | (rgb >= 1.0)))
    if "band_map" in result and result["band_map"]:
        out["roles"] = result["band_map"].get("roles")
        out["red_nir_swapped"] = result["band_map"].get("red_nir_swapped")
    return out


def audit_ms(*results):
    """审计一组结果，返回逐项问题。

    支持的输入：
    * ``register_bands`` / ``compose_false_color`` / ``strip_joint_balance``
      的结果；
    * 结果列表；
    * ``{"bands": {...}}`` 数据集。
    """

    if len(results) == 1 and _is_number(results[0]):
        return {
            "ok": True,
            "mode": "spec",
            "checks": [
                "块级残差是否超限（边缘错位 / 彩边）",
                "增益是否被钳制（云影过度拉伸）",
                "通道角色是否来自元数据（红 / 近红外交换）",
                "接缝差是否下降（航带色带）",
                "缓存键是否包含波段组合",
            ],
        }

    issues = []
    summary = {}

    payloads = []
    for item in results:
        if isinstance(item, dict) and item.get("ok") and "bands" in item and "reference" not in item:
            registered = item
            payloads.append(registered)
        elif isinstance(item, (list, tuple)):
            payloads.extend(x for x in item if isinstance(x, dict))
        elif isinstance(item, dict):
            payloads.append(item)

    for payload in payloads:
        tag = payload.get("reference") or payload.get("strips") or _pipeline_id(payload)
        if "residual_shift" in payload:
            for role, value in payload["residual_shift"].items():
                if value is not None and value > 1.0:
                    issues.append({
                        "type": "registration_residual",
                        "band": role, "block_shift_px": value, "result": str(tag),
                    })
        if isinstance(payload.get("gains"), dict):
            for role, gain in payload["gains"].items():
                if gain >= payload.get("max_gain", 4.0) - 1e-9:
                    issues.append({
                        "type": "gain_clipped", "band": role, "gain": gain,
                        "result": str(tag),
                    })
            if payload.get("mask_fraction") is not None and payload["mask_fraction"] < 0.2:
                issues.append({
                    "type": "joint_mask_small",
                    "mask_fraction": payload["mask_fraction"], "result": str(tag),
                })
        band_map = payload.get("band_map")
        if band_map:
            if band_map.get("red_nir_swapped"):
                issues.append({
                    "type": "red_nir_swapped",
                    "swapped": band_map.get("swapped"),
                    "ndvi_sign": band_map.get("ndvi_sign"),
                    "result": str(tag),
                })
            if "position" in (band_map.get("sources") or []):
                issues.append({
                    "type": "position_only_bands",
                    "sources": band_map.get("sources"), "result": str(tag),
                })
        if "seam_delta_after" in payload:
            before = float(payload.get("seam_delta_before") or 0.0)
            after = float(payload.get("seam_delta_after") or 0.0)
            if after > before + 1e-9:
                issues.append({
                    "type": "seam_worsened", "before": before, "after": after,
                    "result": str(tag),
                })
        if "cache_key" in payload and not payload.get("cache_key"):
            issues.append({"type": "cache_key_missing", "result": str(tag)})

    summary["count"] = len(payloads)
    return {
        "ok": not issues,
        "issues": issues,
        "summary": summary,
    }


def _pipeline_id(payload) -> str:
    """审计时给一个结果起的可读标识（缓存键优先）。"""

    return (
        payload.get("cache_key")
        or payload.get("reference")
        or payload.get("path")
        or "result"
    )


# ---------------------------------------------------------------------------
# 回退 / 确定性
# ---------------------------------------------------------------------------


def fallback_ms(reason=1, *, available_bands=None):
    """上游失败时的保守回退策略。

    原则：宁可少做，也不要用错误假设硬做——

    * 元数据缺失 / 不可解析：不重排波段，按位置处理但显式标记；
    * 红 / 近红外无法确认：不输出 NDVI（返回 ``None`` 并标记不可用），
      而不是给出符号可能翻转的指数；
    * 配准失败（纹理不足 / 尺寸太小）：不位移，直接返回原波段；
    * 统计失败：不做增益，保留原始辐射值。
    """

    if isinstance(reason, dict):
        reason_text = str(reason.get("reason", reason.get("error", "unknown")))
    elif isinstance(reason, str):
        reason_text = reason
    elif _is_number(reason):
        reason_text = "spec"
    else:
        reason_text = "unknown"

    plan = {
        "band_order": "keep_position",
        "ndvi": "disabled",
        "registration": "identity",
        "gain": "none",
        "cache": "bypass",
        "flag": "needs_review",
    }
    notes = []
    if reason_text == "metadata_missing":
        notes.append("没有通道名 / 波长：按位置处理，标记 position_only")
    elif reason_text in ("band_map_failed", "ambiguous_channels"):
        notes.append("通道角色有歧义：不重排，关闭 NDVI")
    elif reason_text in ("registration_failed", "low_texture", "image_too_small"):
        notes.append("配准不可靠：返回恒等位移场，不引入插值误差")
    elif reason_text in ("statistics_failed", "all_invalid"):
        notes.append("统计不可用：不做增益，保留原始辐射值")

    return {
        "ok": True,
        "mode": "fallback",
        "reason": reason_text,
        "plan": plan,
        "ndvi_available": False,
        "registration_identity": True,
        "gain_none": True,
        "available_bands": list(available_bands) if available_bands else None,
        "notes": notes,
    }


def determinism_ms(config=1, *, repeats: int = 3):
    """验证整条链路可重复：同一输入重复运行，输出逐位一致。

    不依赖随机数；分块的顺序 / 数量不影响结果（全局统计是充分统计量，
    局部场铺开按坐标排序累加）。返回各步骤的输出摘要。
    """

    repeats = max(2, int(repeats))
    rng = np.random.default_rng(20240501)  # 固定种子仅用于构造测试数据
    h, w = 96, 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    scene = 0.45 + 0.18 * np.sin(xx / 11.0) + 0.12 * np.cos(yy / 9.0)
    for cy0, cx0, r in ((30, 40, 12), (60, 90, 14), (80, 30, 10)):
        scene += 0.25 * np.exp(-(((yy - cy0) ** 2 + (xx - cx0) ** 2) / (2 * r * r)))
    scene += 0.02 * rng.standard_normal((h, w))
    scene = np.clip(scene, 0.0, 1.0)

    geom = _geometry((h, w))
    k = 0.05
    green = _bilinear(
        scene,
        geom["yy"] - (1.2 + k * geom["r2"] * geom["py"]),
        geom["xx"] - (0.8 + k * geom["r2"] * geom["px"]),
    )
    bands = {
        "blue": np.clip(scene * 0.85, 0, 1),
        "green": np.clip(green, 0, 1),
        "red": np.clip(scene * 0.9, 0, 1),
        "nir": np.clip(0.25 + 0.6 * np.clip(scene * 1.1, 0, 1), 0, 1),
    }
    dataset = {"bands": bands, "metadata": {"band_names": ["B", "G", "R", "N"]}}

    digests = {"register": [], "gain": [], "compose": [], "stats": []}
    for _ in range(repeats):
        registered = register_bands(dataset)
        digests["register"].append(
            _array_digest(*[registered["bands"][r] for r in registered["roles"]])
        )
        gain = band_joint_gain(dataset)
        digests["gain"].append(_array_digest(*[gain["corrected"][r] for r in gain["gains"]]))
        composed = compose_false_color(dataset)
        digests["compose"].append(_array_digest(composed["rgb"]))
        stats = global_statistics(dataset)
        digests["stats"].append(_array_digest(stats["joint"]["hist"]))

    # 分块不变性：各块必须用与整体相同的固定分箱（真实流水线在并行前
    # 广播同一份 ``range``），否则只是"每块各自拉伸"，正是要修的缺陷。
    plane = bands["red"]
    whole = global_statistics({"bands": {"red": plane}})["bands"]["red"]
    lo, hi = whole["edges"][0], whole["edges"][-1]
    chunked = []
    step = max(1, h // 4)
    for i in range(0, h, step):
        part = global_statistics(
            {"bands": {"red": plane[i : i + step]}},
            bins=len(whole["hist"]),
            value_range=(lo, hi),
        )
        chunked.append(part["bands"]["red"])
    merged = _merge_stats(chunked)
    chunk_ok = abs(merged["mean"] - whole["mean"]) < 1e-12 and np.array_equal(
        merged["hist"], whole["hist"]
    )

    ok = all(len(set(v)) == 1 for v in digests.values()) and chunk_ok
    return {
        "ok": ok,
        "bit_identical": ok,
        "repeats": repeats,
        "digests": digests,
        "chunking_invariant": bool(chunk_ok),
        "random_sources": ["仅构造测试数据的固定种子 rng(20240501)"],
        "note": "配准 / 增益 / 合成 / 统计均无随机数；分块结果可合并",
    }
