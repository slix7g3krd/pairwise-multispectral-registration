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

期望全部通过。
