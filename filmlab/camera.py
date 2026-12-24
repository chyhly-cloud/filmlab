"""相机光谱敏感度层 (T61, docs/tasks/T61_CAMERA_SPECTRAL.md): 用实测的相机光谱敏感度修正 "相机 → 标准观察者" 这一步。

RAW 解码 (libraw) 对所有光源用同一个 D65 的 3×3 矩阵把相机 RGB 变成 sRGB。相机的滤色片与人眼的配色函数不成线性关系
(同色异谱), 所以这个矩阵在钠灯、荧光灯、LED 下偏差明显, 偏差随后被当成物体颜色送进胶片。
知道敏感度后, 在每种光源下分别拟合 相机 RGB → 理想观察者的线性 sRGB: 二阶根多项式 (Finlayson 等 2015; 六项 r g b √rg √gb √rb,
对曝光倍数保持一次齐次, 所以重建的高光也适用), 白点精确; 训练集是引擎自带的合成反射光谱, 与真实照片无关。
下游 (光谱重建、胶片感光度) 不变。敏感度数据: rawtoaces-data (Apache-2.0), 52 台相机。"""
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import lights, spectral

_DATA = Path(__file__).parent / "data" / "camera_sensitivity.json"
# 同一台相机在不同地区的 EXIF 名称 (Canon 官方对照)
_ALIASES = {"eosdigitalrebelxti": "digitalrebelxti", "eos400ddigital": "digitalrebelxti", "eoskissdigitalx": "digitalrebelxti",
            "eosrebelsl1": "eos100d", "eoskissx7": "eos100d", "eosrebelsl2": "eos200d", "eoskissx9": "eos200d",
            "eosrebelsl3": "eos200dii", "eos250d": "eos200dii", "eoskissx10": "eos200dii", "eosrebelt3i": "eos600d", "eoskissx5": "eos600d",
            "eosr5markii": "eosr5m2", "eosr6markii": "eosr6m2", "ilce6400a": "ilce6400"}
_MAKERS = ("canon", "nikoncorporation", "nikon", "fujifilm", "panasonic", "sony", "hasselblad", "arri", "arashivision")


def _norm(s):
    s = re.sub(r"[^a-z0-9]", "", str(s).lower())
    for m in _MAKERS:
        if s.startswith(m):
            s = s[len(m):]
    return _ALIASES.get(s, s)


@lru_cache(maxsize=1)
def _table():
    d = json.loads(_DATA.read_text())
    assert d["wavelengths"] == [380, 780, 5] and len(spectral.WAVELENGTHS) == 81
    return {k: np.array(v["rgb"], float).T for k, v in d["cameras"].items()}


def names():
    return list(_table())


def find(model):
    """EXIF 机型名 (可带厂商名) → 数据里的名字; 没有实测数据时返回 None (不用相近机型代替)。"""
    n = _norm(model)
    return next((k for k in _table() if _norm(k) == n), None) if n else None


def _root(x):
    x = np.clip(x, 0.0, None)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    return np.stack([r, g, b, np.sqrt(r * g), np.sqrt(g * b), np.sqrt(r * b)], -1)


@dataclass(eq=False)
class Camera:
    name: str
    to_cam: np.ndarray                  # 线性 sRGB (libraw 矩阵的输出) → 日光白平衡后的相机 RGB (libraw 矩阵的逆)
    _fits: dict = field(default_factory=dict, repr=False)

    @property
    def sensitivity(self):
        return _table()[self.name]

    def fit(self, light_spec):
        """该光源下 根多项式 (6 项) → 线性 sRGB 的系数 (6, 3)。"""
        L = np.asarray(light_spec, float)
        key = L.tobytes()
        if key not in self._fits:
            S, T = self.sensitivity, lights.training_reflectances()
            wb = spectral.illuminant("D65") @ S
            k = 1.0 / (lights.camera_rgb(L) @ np.array([0.2126, 0.7152, 0.0722]))
            X, Y = _root(T * L * k @ S / wb), lights.camera_rgb(T * L) * k
            wx, wy = _root(L * k @ S / wb), lights.camera_rgb(L) * k
            n = X.shape[1]
            G = X.T @ X + 1e-9 * np.trace(X.T @ X) / n * np.eye(n)
            K = np.block([[G, wx[:, None]], [wx[None], np.zeros((1, 1))]])     # 白点精确: 拉格朗日乘子
            self._fits[key] = np.linalg.solve(K, np.vstack([X.T @ Y, wy[None]]))[:n]
        return self._fits[key]

    def observe(self, rgb, light_spec):
        """libraw 给出的线性 sRGB → 理想观察者在该光源下会看到的线性 sRGB。"""
        return _root(np.asarray(rgb, float) @ self.to_cam.T) @ self.fit(light_spec)

    def through(self, response, light_spec):
        """响应函数 (线性 sRGB → 三层曝光) 前接相机修正。"""
        return lambda rgb: response(self.observe(rgb, light_spec))


def raw_to_cam(xyz_to_cam):
    """RAW 的 XYZ → 相机矩阵 (rawpy rgb_xyz_matrix) → 线性 sRGB → 白平衡相机 RGB (行和为 1, 与 libraw 的 cam_xyz_coeff 相同)。"""
    M = np.asarray(xyz_to_cam, float)[:3] @ spectral._SRGB_TO_XYZ
    s = M.sum(1)
    if not np.all(np.isfinite(M)) or np.any(s <= 0) or abs(np.linalg.det(M)) < 1e-9:
        return None
    return M / s[:, None]


def for_raw(path):
    """RAW 文件 → Camera; 机型没有实测数据, 或 RAW 没有颜色矩阵 / 日光白平衡系数 (libraw 退回相机白平衡) 时返回 None。"""
    import rawpy
    from . import rawio
    tags = rawio._exif(path)
    model = tags.get("Image Model")
    name = find(model) if model is not None else None
    if name is None:
        return None
    with rawpy.imread(str(path)) as raw:
        N, wb = raw_to_cam(raw.rgb_xyz_matrix), np.array(raw.daylight_whitebalance[:3], float)
    if N is None or not np.all(np.isfinite(wb)) or wb.min() <= 0:
        return None
    return Camera(name, N)
