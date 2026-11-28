# pairwise-multispectral-registration

## 领域

游戏、图形与多媒体

## 主题

多光谱波段配准与假彩色合成

## 说明

畸变感知配准、波段联合增益、元数据通道映射。

初始状态下 `imaging/multispectral_align.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

## 修复内容

| 缺陷 | 修复 | 主要入口 |
|---|---|---|
| 配准按整幅单应，镜头畸变与地物视差让边缘波段错位、树冠出现彩边 | 相似变换 + 径向畸变项 `k*r²*p`，再由分块 NCC 残差场补地物视差；NCC 取绝对值，波段间对比度反转不会推反 | `distortion_aware_register` / `register_bands` |
| 各波段曝光 / 增益独立，云影被拉伸、阴影噪声放大、指数饱和 | 在**同一个**联合掩膜上做鲁棒线性对齐（中位数 / MAD），增益有上限，不做直方图均衡 | `band_joint_gain` |
| 按文件元数据顺序读取，红 / 近红外交换导致 NDVI 符号翻转 | 按通道名 / 波长解析角色，报告交换对与 `ndvi_sign`；加载与合成只按角色取波段 | `metadata_band_map` / `load_multispectral` / `compose_false_color` |
| 航带各自直方图拉伸，接缝色差、重叠区色带、水体边界断裂 | 所有航带的增益 / 偏移放进一个线性最小二乘联立求解（重叠像素为约束，Huber 鲁棒），羽化融合 | `strip_joint_balance` |
| 分块并行统计量不共享，块边界增益跳变 | 提供可合并的充分统计量（和、平方和、固定分箱直方图），分位数只从合并直方图求 | `global_statistics` |
| 缓存键不含波段组合，不同组合结果串用 | 键含有序波段组合、内容摘要、处理参数与算法版本 | `cache_key_band_combo` |

## 约定

* 所有公开入口不抛异常：非法输入返回 `{"ok": False, "error": ...}`。
* 标量输入（如 `fn(1)`）返回该函数的契约说明。
* 单波段为 `float64`、`(H, W)`；数据集为 `{"bands": {角色: 2D}, "metadata": {...}}`。
* 采样越界反射延拓，无黑边；无随机数，重复运行逐位一致。
* 依赖：`numpy`（必需），`opencv-python` / `Pillow`（可选，仅图像读写）。

## 测试

`tests/test_multispectral_align.py` 是原有契约测试；`tests/test_multispectral_fixes.py`
针对上述六类缺陷逐项回归，测试素材由 `tests/ms_scene.py` 确定性生成。
