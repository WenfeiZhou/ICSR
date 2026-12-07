"""Ground-truth instances and their disjoint background neighborhoods on the native mask grid."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy import ndimage
import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Spec:
    radius: float = 5.0
    eps: float = 1e-6
    coord_scale: float = 3.0
    target_samples: int = 8
    background_samples: int = 8
    hard_samples: int = 4
    temperature: float = 0.1
    feature_dim: int = 32
    hidden_dim: int = 64
    embedding_dim: int = 32

    def __post_init__(self) -> None:
        if self.radius < 0 or not (0 < self.eps < 0.1) or self.coord_scale <= 0:
            raise ValueError("区域半径、eps、坐标尺度非法")
        if min(self.target_samples, self.background_samples) < 1 or self.hard_samples < 0:
            raise ValueError("抽样个数非法")
        if self.temperature <= 0 or min(self.feature_dim, self.hidden_dim, self.embedding_dim) < 1:
            raise ValueError("温度或特征维度非法")


@dataclass(frozen=True)
class Region:
    image: int
    label: int
    key: int  # 当前batch唯一GT实例标识，不用于神经网络输入
    positive: np.ndarray  # 原始P/GT网格的展平索引
    background: np.ndarray  # 唯一归属、Y严格为0的邻域背景


@dataclass
class Population:
    regions: list[Region]
    far_background: list[np.ndarray]
    height: int
    width: int
    batch: int


def _check_map(t: Tensor, name: str) -> None:
    if t.ndim != 4 or t.shape[1] != 1 or not t.is_floating_point():
        raise ValueError(f"{name}须为浮点B×1×H×W")
    if not bool(torch.isfinite(t).all()) or bool(((t < 0) | (t > 1)).any()):
        raise ValueError(f"{name}须为有限[0,1]数值")


def build_population(y: Tensor, spec: Spec = Spec()) -> Population:
    """只在GT上做8连通与距离变换。所有GT保留；背景唯一归属最近GT支持。

    Y>.5为实例；Y==0可作背景；其余灰度仅由原主损失处理。
    距离是当前训练P网格的欧氏像素距离；同距离归最小组件标签。
    """
    _check_map(y, "GT")
    arr = y.detach().cpu().double().numpy()[:, 0]
    b, h, w = arr.shape
    regions: list[Region] = []
    far: list[np.ndarray] = []
    for i in range(b):
        lab, count = ndimage.label(arr[i] > 0.5, structure=np.ones((3, 3), np.uint8))
        best = np.full((h, w), np.inf, dtype=np.float64)
        owner = np.zeros((h, w), dtype=np.int32)
        for j in range(1, count + 1):
            dist = ndimage.distance_transform_edt(lab != j)
            replace = dist < best  # 严格小于保留先出现的小label
            best[replace] = dist[replace]
            owner[replace] = j
        for j in range(1, count + 1):
            pos = np.flatnonzero(lab.ravel() == j).astype(np.int64)
            bg = np.flatnonzero(((owner == j) & (best <= spec.radius) & (arr[i] == 0)).ravel())
            regions.append(Region(i, j, len(regions), pos, bg.astype(np.int64)))
        far.append(np.flatnonzero(((arr[i] == 0) & (best > spec.radius)).ravel()).astype(np.int64))
    return Population(regions, far, h, w, b)
