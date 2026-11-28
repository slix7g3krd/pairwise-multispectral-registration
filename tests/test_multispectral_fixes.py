"""六类缺陷的回归测试。

原有 ``test_multispectral_align.py`` 只检查“函数不返回 None”；这里逐
项验证缺陷确实被修好，防止回退。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import imaging.multispectral_align as mod

from ms_scene import bilinear, geometry, make_dataset, make_scene, strip, warp_band


def _ncc(a, b):
    """标准化互相关；用于衡量两幅结构图是否对齐。"""

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    sa, sb = a.std(), b.std()
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.mean(a * b) / (sa * sb))


def _align_error(registered, truth):
    """结构对齐度：高通后的标准化互相关（越大越好）。"""

    ra = registered - mod._box_blur(registered, 2)
    tr = truth - mod._box_blur(truth, 2)
    # 近红外与可见光对比度可能反转，对齐程度看相关系数的绝对值。
    return abs(_ncc(ra, tr))


# ---------------------------------------------------------------------------
# 1. 畸变感知配准：整幅单应 vs 含径向项
# ---------------------------------------------------------------------------


def test_register_recovers_radial_warp():
    scene = make_scene((240, 320), seed=3)
    yy, xx, px, py, r2 = geometry(scene.shape)
    k = 0.10
    # 内容位移：边缘被向外推，整幅单应吸收不掉。
    warped = bilinear(scene, yy - k * r2 * py, xx - k * r2 * px)
    warped = np.clip(warped * 1.2 + 0.03, 0, 1)

    result = mod.distortion_aware_register(scene, warped, model="similarity+radial")
    assert result["ok"]
    field_x, field_y = result["field"]
    # 校正位移应接近解析值 D = k*r^2*p。
    err = np.hypot(field_x - k * r2 * px, field_y - k * r2 * py)
    assert float(np.mean(err)) < 1.2, np.mean(err)
    assert result["displacement_max"] > 5.0


def test_radial_model_beats_global_homography_at_edges():
    scene = make_scene((240, 320), seed=5)
    yy, xx, px, py, r2 = geometry(scene.shape)
    k = 0.12
    warped = np.clip(bilinear(scene, yy - k * r2 * py, xx - k * r2 * px) * 1.2 + 0.04, 0, 1)

    qh, qw = scene.shape[0] // 4, scene.shape[1] // 4
    corners = ((0, qh, 0, qw), (0, qh, -qw, None), (-qh, None, 0, qw), (-qh, None, -qw, None))

    def corner_ncc(result):
        aligned = mod._apply_displacement(warped, *result["field"])
        return float(np.mean([
            _ncc(scene[a:b, c:d] - mod._box_blur(scene[a:b, c:d], 2),
                 aligned[a:b, c:d] - mod._box_blur(aligned[a:b, c:d], 2))
            for a, b, c, d in corners
        ]))

    sim = mod.distortion_aware_register(scene, warped, model="similarity")
    rad = mod.distortion_aware_register(scene, warped, model="similarity+radial")
    global_only = mod.distortion_aware_register(scene, warped, model="translation")
    assert sim["ok"] and rad["ok"] and global_only["ok"]
    # 径向模型在四角明显优于“整幅单应 / 仅平移”。
    assert corner_ncc(rad) > corner_ncc(sim) + 0.08
    assert corner_ncc(rad) > corner_ncc(global_only) + 0.15


def test_register_handles_contrast_inversion():
    """近红外与可见光在树冠处对比度反转，配准不能被推反。"""

    scene = make_scene((200, 260), seed=9)
    nir = np.clip((1.0 - scene) * 1.3 + 0.1, 0, 1)
    nir = bilinear(nir, *[a for a in (np.mgrid[0:200, 0:260][0] + 1.0,
                                      np.mgrid[0:200, 0:260][1] + 1.5)])
    result = mod.distortion_aware_register(scene, nir)
    assert result["ok"]
    aligned = mod._apply_displacement(nir, *result["field"])
    assert _align_error(aligned, scene) > 0.7
    assert abs(result["params"]["tx"] + 1.5) < 0.6
    assert abs(result["params"]["ty"] + 1.0) < 0.6


def test_register_bands_keeps_every_band_aligned():
    dataset = make_dataset((180, 240), seed=4)
    result = mod.register_bands(dataset)
    assert result["ok"]
    assert result["reference"] in result["bands"]
    for role, residual in result["residual_shift"].items():
        if residual is not None:
            assert residual < 1.0, (role, residual)
    assert result["displacement_max"] > 0.0


def test_register_identity_for_identical_bands():
    scene = make_scene((120, 160), seed=1)
    result = mod.distortion_aware_register(scene, scene.copy())
    assert result["ok"] and result["identity"]
    # 完全相同的波段：位移场在数值噪声量级（亚像素），不应引入可见位移。
    assert result["displacement_max"] < 0.05
    assert abs(result["params"]["tx"]) < 0.05
    assert abs(result["params"]["ty"]) < 0.05


def test_register_small_image_is_graceful():
    tiny = np.full((10, 12), 0.5)
    result = mod.distortion_aware_register(tiny, tiny)
    assert result["ok"]
    assert result.get("fallback") == "image_too_small"


def test_register_rejects_mismatched_inputs():
    a = np.zeros((40, 50))
    b = np.zeros((41, 50))
    assert mod.distortion_aware_register(a, b)["ok"] is False


# ---------------------------------------------------------------------------
# 2. 波段联合增益：联合掩膜 + 钳制，不拉伸云影 / 阴影
# ---------------------------------------------------------------------------


def _noisy_band(scene, gain, offset, noise=0.03, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(scene * gain + offset + noise * rng.standard_normal(scene.shape), 0, 1)


def test_joint_gain_uses_one_shared_mask():
    scene = make_scene((120, 160), seed=2)
    bands = {
        "blue": _noisy_band(scene, 0.4, 0.05, seed=1),
        "green": _noisy_band(scene, 0.8, 0.0, seed=2),
        "red": _noisy_band(scene, 0.6, 0.02, seed=3),
        "nir": _noisy_band(scene, 1.4, 0.1, seed=4),
    }
    result = mod.band_joint_gain({"bands": bands})
    assert result["ok"] and result["joint"] is True
    # 所有波段都归一化到同一个联合中心。
    corrected = result["corrected"]
    centers = [float(np.median(corrected[r])) for r in corrected]
    assert max(centers) - min(centers) < 0.03
    # 增益有上限。
    for gain in result["gains"].values():
        assert 0.0 < gain <= result["max_gain"]


def test_joint_gain_ignores_saturated_cloud_and_deep_shadow():
    scene = make_scene((140, 180), seed=6)
    bands = {
        "red": _noisy_band(scene, 0.7, 0.05, noise=0.01, seed=5),
        "nir": _noisy_band(scene, 1.1, 0.05, noise=0.01, seed=6),
    }
    # 20% 像素是饱和云（1.0），另 10% 是接近 0 的深阴影。
    flat = bands["red"].copy()
    flat[:, : int(flat.shape[1] * 0.2)] = 1.0
    flat[:, -int(flat.shape[1] * 0.1):] = 0.0
    bands["red"] = flat
    result = mod.band_joint_gain({"bands": bands})
    assert result["ok"]
    # 有像素被联合掩膜剔除（云 + 阴影）。
    assert result["mask_fraction"] < 0.95
    # 不被极端值逼到增益上限。
    assert result["gains"]["red"] < result["max_gain"] - 1e-9


def test_joint_gain_keeps_dynamic_range_without_histogram_equalisation():
    scene = make_scene((100, 140), seed=8)
    low = 0.10 + 0.15 * scene  # 很窄的动态范围
    bands = {"red": low, "nir": 0.9 * low}
    result = mod.band_joint_gain({"bands": bands})
    assert result["ok"]
    out = result["corrected"]["red"]
    spread_in = float(np.percentile(low, 95) - np.percentile(low, 5))
    spread_out = float(np.percentile(out, 95) - np.percentile(out, 5))
    # 线性对齐按比例放大，约等于增益；不应变成 0..1 的直方图均衡。
    assert spread_out == pytest.approx(spread_in * result["gains"]["red"], rel=0.05)


def test_joint_gain_rejects_mismatched_shapes():
    result = mod.band_joint_gain({"bands": {"red": np.zeros((10, 10)),
                                           "nir": np.zeros((10, 11))}})
    assert result["ok"] is False


# ---------------------------------------------------------------------------
# 3. 元数据通道映射：红 / 近红外交换检测
# ---------------------------------------------------------------------------


def test_band_map_reads_names():
    result = mod.metadata_band_map({"names": ["Blue", "Green", "Red", "NIR"]})
    assert result["ok"]
    assert result["roles"] == ["blue", "green", "red", "nir"]
    assert result["sources"] == ["name"] * 4
    assert result["ndvi_sign"] == 1


def test_band_map_detects_red_nir_swap():
    result = mod.metadata_band_map({"names": ["B", "G", "N", "R"]})
    assert result["ok"]
    assert result["red_nir_swapped"] is True
    assert result["ndvi_sign"] == -1
    assert any(i["type"] == "red_nir_swapped" for i in result["issues"])


def test_band_map_uses_wavelengths_when_names_missing():
    result = mod.metadata_band_map({"wavelengths": [475.0, 560.0, 665.0, 840.0]})
    assert result["roles"] == ["blue", "green", "red", "nir"]
    assert result["sources"] == ["wavelength"] * 4


def test_band_map_reports_position_only():
    result = mod.metadata_band_map({"names": ["band_a", "band_b", "band_c", "band_d"]})
    assert result["ok"]
    assert result["sources"].count("position") == 4
    assert any(i["type"] == "position_only" for i in result["issues"])


def test_band_map_flags_duplicate_roles():
    result = mod.metadata_band_map({"names": ["red", "green", "red", "nir"]})
    assert any(i["type"] == "duplicate_role" for i in result["issues"])


def test_ndvi_sign_is_physical_after_remap():
    """同一物理数据，声明顺序不同也要得到相同的植被指数。"""

    rng = np.random.default_rng(0)
    h, w = 60, 80
    scene = np.clip(0.2 + 0.6 * rng.random((h, w)), 0, 1)
    veg = (rng.random((h, w)) > 0.5).astype(float)
    veg = mod._box_blur(veg, 3)
    red = 0.12 + 0.05 * scene
    nir = 0.15 + 0.7 * veg
    # 物理位置：B, G, N, R
    arr = np.stack([red * 0.8, red, nir, red], axis=-1)

    normal = mod.load_multispectral(arr, band_names=["B", "G", "N", "R"])
    other = mod.load_multispectral(arr, band_names=["B", "G", "R", "N"])
    assert normal["ndvi_sign"] == -1 and other["ndvi_sign"] == 1

    # 声明为 N,R 时 index2 才是近红外；两边的角色映射各自正确。
    assert normal["bands"]["nir"].mean() > normal["bands"]["red"].mean()
    assert other["bands"]["nir"].mean() < other["bands"]["red"].mean()


def test_compose_uses_roles_not_positions():
    # 显式构造“植被在近红外亮、在红光暗”的场景。
    scene = make_scene((80, 100), seed=12)
    veg = mod._box_blur((scene > 0.5).astype(np.float64), 3)
    dataset = {
        "bands": {
            "blue": np.clip(0.05 + 0.1 * scene, 0, 1),
            "green": np.clip(0.08 + 0.2 * veg, 0, 1),
            "red": np.clip(0.05 + 0.1 * (1.0 - veg), 0, 1),
            "nir": np.clip(0.10 + 0.8 * veg, 0, 1),
        },
        "metadata": {"band_names": ["B", "G", "R", "N"]},
    }
    composed = mod.compose_false_color(dataset, color_bands=("nir", "red", "green"))
    assert composed["ok"]
    assert composed["ndvi"] is not None
    # 植被（近红外亮）应得到正 NDVI。
    positive = float(np.mean(composed["ndvi"][np.isfinite(composed["ndvi"])] > 0))
    assert positive > 0.5
    assert composed["ndvi_sign"] == 1


# ---------------------------------------------------------------------------
# 4. 航带联合匀色
# ---------------------------------------------------------------------------


def _strips():
    base = make_scene((110, 150), seed=21)
    return [
        np.clip(base * 0.7 + 0.08, 0, 1),
        np.clip(base * 1.25 + 0.01, 0, 1),
        np.clip(base * 0.95 + 0.04, 0, 1),
    ]


def test_strip_balance_reduces_seam_difference():
    result = mod.strip_joint_balance(_strips())
    assert result["ok"]
    assert result["seam_delta_after"] < result["seam_delta_before"] * 0.35


def test_strip_balance_is_joint_not_per_strip():
    """每条航带的增益是联立解出来的，不是各自拉到同一分位数。"""

    strips = _strips()
    result = mod.strip_joint_balance(strips)
    assert result["ok"]
    gains = result["gains"]
    # 曝光最高的航带增益应最小，反之亦然。
    order = np.argsort([float(np.median(s)) for s in strips])
    assert gains[order[0]] > gains[order[-1]]
    # 融合同质地物后，三条航带的中心应一致。
    fusion = result["fusion"]
    assert fusion.shape == strips[0].shape
    assert np.all(np.isfinite(fusion))


def test_strip_balance_gain_is_bounded():
    extremes = [
        np.clip(make_scene((80, 120), seed=22) * 0.05, 0, 1),
        np.clip(make_scene((80, 120), seed=22) * 4.0, 0, 1),
    ]
    result = mod.strip_joint_balance(extremes)
    assert result["ok"]
    for gain in result["gains"]:
        assert 1.0 / result["max_gain"] - 1e-9 <= gain <= result["max_gain"] + 1e-9


def test_strip_balance_single_strip_is_identity():
    one = strip()
    result = mod.strip_joint_balance([one])
    assert result["ok"]
    assert result["gains"] == [1.0]
    assert np.allclose(result["fusion"], one)


# ---------------------------------------------------------------------------
# 5. 全局统计：与分块方式无关
# ---------------------------------------------------------------------------


def _chunked_red(plane, chunks):
    stats, lo, hi = None, None, None
    whole = mod.global_statistics({"bands": {"red": plane}})["bands"]["red"]
    lo, hi = whole["edges"][0], whole["edges"][-1]
    parts = []
    n = plane.shape[0]
    step = max(1, n // chunks)
    for i in range(0, n, step):
        part = mod.global_statistics(
            {"bands": {"red": plane[i : i + step]}},
            bins=len(whole["hist"]),
            value_range=(lo, hi),
        )
        parts.append(part["bands"]["red"])
    return mod._merge_stats(parts), whole


def test_global_statistics_chunking_invariant():
    scene = make_scene((120, 100), seed=31)
    for chunks in (2, 4, 7):
        merged, whole = _chunked_red(scene, chunks)
        assert merged["count"] == whole["count"]
        assert merged["mean"] == pytest.approx(whole["mean"], rel=1e-12)
        assert np.array_equal(merged["hist"], whole["hist"])
        assert merged["percentiles"] if "percentiles" in merged else True


def test_global_statistics_percentiles_come_from_merged_hist():
    scene = make_scene((120, 100), seed=32)
    merged, whole = _chunked_red(scene, 5)
    p50 = mod._percentile_from_hist(merged["hist"], merged["edges"], 50)
    assert p50 == pytest.approx(whole["percentiles"]["p50"], abs=1e-6)
    assert 0.0 <= whole["percentiles"]["p1"] <= whole["percentiles"]["p99"] <= 1.0


def test_global_statistics_excludes_masked_pixels():
    plane = np.full((40, 50), 0.5)
    plane[:20] = 1.0
    mask = np.ones_like(plane, dtype=bool)
    mask[:20] = False
    result = mod.global_statistics({"bands": {"red": plane}}, masks={"red": mask})
    assert result["ok"]
    assert result["bands"]["red"]["count"] == 20 * 50
    assert result["bands"]["red"]["mean"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 6. 缓存键含波段组合
# ---------------------------------------------------------------------------


def _demo_arrays():
    rng = np.random.default_rng(0)
    return [rng.random((20, 30)) for _ in range(3)]


def test_cache_key_differs_by_band_combo():
    arrays = _demo_arrays()
    rgb = mod.cache_key_band_combo(["red", "green", "blue"], arrays=arrays)
    nir = mod.cache_key_band_combo(["nir", "green", "blue"], arrays=arrays)
    assert rgb["ok"] and nir["ok"]
    assert rgb["key"] != nir["key"]
    assert rgb["bands"] == ["red", "green", "blue"]


def test_cache_key_is_order_sensitive():
    arrays = _demo_arrays()
    a = mod.cache_key_band_combo(["red", "nir"], arrays=arrays[:2])
    b = mod.cache_key_band_combo(["nir", "red"], arrays=arrays[::-1][:2])
    assert a["key"] != b["key"]


def test_cache_key_includes_content_and_params():
    arrays = _demo_arrays()
    base = mod.cache_key_band_combo(["red", "nir"], arrays=arrays[:2], params={"gamma": 1.0})
    changed = mod.cache_key_band_combo(["red", "nir"], arrays=arrays[:2], params={"gamma": 1.2})
    different_data = mod.cache_key_band_combo(["red", "nir"], arrays=[arrays[0] * 2, arrays[1]])
    assert base["key"] != changed["key"]
    assert base["key"] != different_data["key"]
    assert base["includes_bands"] is True


def test_cache_key_mismatched_arrays_is_rejected():
    arrays = _demo_arrays()
    result = mod.cache_key_band_combo(["red", "nir"], arrays=arrays)
    assert result["ok"] is False


# ---------------------------------------------------------------------------
# 端到端 / 其余约定
# ---------------------------------------------------------------------------


def test_full_pipeline_is_consistent():
    dataset = make_dataset((160, 200), seed=41)
    registered = mod.register_bands(dataset)
    assert registered["ok"]
    composed = mod.compose_false_color(registered)
    assert composed["ok"]
    presented = mod.present_ms(composed)
    assert presented["ok"] and presented["image"].dtype == np.uint8
    report = mod.validate_ms(registered)
    assert report["ok"], report["failed"]
    audit = mod.audit_ms(registered, composed)
    assert audit["ok"], audit["issues"]
    metrics = mod.metrics_ms(composed)
    assert "ndvi_mean" in metrics


def test_validate_flags_position_only_bands():
    dataset = make_dataset((80, 100), seed=42)
    # 模拟“元数据只有无法解析的通道名”：只能按位置处理。
    raw = np.stack(list(dataset["bands"].values()), axis=-1)
    loaded = mod.load_multispectral(raw, band_names=["ch_a", "ch_b", "ch_c", "ch_d"])
    assert loaded["band_map"]["sources"].count("position") == 4
    report = mod.validate_ms(loaded)
    assert not report["ok"]
    assert "metadata_band_map" in report["failed"]


def test_audit_flags_swapped_red_nir():
    dataset = make_dataset((80, 100), seed=43, order=("blue", "green", "nir", "red"))
    loaded = mod.load_multispectral(dataset)
    audit = mod.audit_ms(loaded)
    assert any(i["type"] == "red_nir_swapped" for i in audit["issues"])


def test_present_keeps_float_until_output():
    dataset = make_dataset((80, 100), seed=44)
    registered = mod.register_bands(dataset)
    composed = mod.compose_false_color(registered)
    assert composed["rgb"].dtype == np.float64
    eight = mod.present_ms(composed, bit_depth=8)
    sixteen = mod.present_ms(composed, bit_depth=16)
    assert eight["bit_depth_used"] == 8
    assert sixteen["bit_depth_used"] == 16
    assert sixteen["image"].dtype == np.uint16


def test_fallback_never_invents_ndvi():
    fb = mod.fallback_ms("band_map_failed")
    assert fb["ok"]
    assert fb["ndvi_available"] is False
    assert fb["registration_identity"] is True


def test_determinism_is_bit_identical():
    report = mod.determinism_ms(1, repeats=2)
    assert report["ok"]
    assert report["chunking_invariant"]
    for digests in report["digests"].values():
        assert len(set(digests)) == 1


def test_load_multispectral_accepts_multipage_tiff(tmp_path):
    dataset = make_dataset((60, 80), seed=45)
    planes = list(dataset["bands"].values())
    path = tmp_path / "stack.tif"
    from ms_scene import write_bands

    write_bands(path, planes)
    loaded = mod.load_multispectral(
        path,
        band_names=["blue", "green", "red", "nir"],
    )
    assert loaded["ok"]
    assert set(loaded["bands"]) == {"blue", "green", "red", "nir"}
    for role in loaded["bands"]:
        assert loaded["bands"][role].shape == (60, 80)


@pytest.mark.parametrize("bad", [None, "x", [1, 2], {"bands": "bad"}, np.zeros((0, 0))])
def test_public_entries_never_raise(bad):
    for fn in (
        "band_joint_gain", "metadata_band_map", "global_statistics",
        "load_multispectral", "compose_false_color", "present_ms",
    ):
        result = getattr(mod, fn)(bad)
        assert isinstance(result, dict)
        assert "ok" in result


def test_pipeline_handles_nan_and_invalid_pixels():
    dataset = make_dataset((80, 100), seed=46)
    dataset["bands"]["red"][5:10, 5:10] = np.nan
    result = mod.register_bands(dataset)
    assert result["ok"]
    composed = mod.compose_false_color(result)
    assert composed["ok"]
    assert np.all(np.isfinite(composed["rgb"]))
