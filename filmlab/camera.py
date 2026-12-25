"""相机光谱敏感度层 (T61, docs/tasks/T61_CAMERA_SPECTRAL.md): 用实测的相机光谱敏感度修正 "相机 → 标准观察者" 这一步。

RAW 解码 (libraw) 对所有光源用同一个 D65 的 3×3 矩阵把相机 RGB 变成 sRGB。相机的滤色片与人眼的配色函数不成线性关系
(同色异谱), 所以这个矩阵在钠灯、荧光灯、LED 下偏差明显, 偏差随后被当成物体颜色送进胶片。
知道敏感度后, 在每种光源下分别拟合 相机 RGB → 理想观察者的线性 sRGB: 二阶根多项式 (Finlayson 等 2015; 六项 r g b √rg √gb √rb,
对曝光倍数保持一次齐次, 所以重建的高光也适用), 白点精确; 训练集是引擎自带的合成反射光谱, 与真实照片无关。
RAW 的矩阵本来就在日光下标定, 所以日光类光源不修正 (T63)。没有实测敏感度的机型由 RAW 自带的颜色矩阵推算 (infer, T63)。
下游 (光谱重建、胶片感光度) 不变。敏感度数据: rawtoaces-data (Apache-2.0), 52 台相机。"""
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import lights, spectral

_DATA = Path(__file__).parent / "data" / "camera_sensitivity.json"
_MATRICES = Path(__file__).parent / "data" / "camera_matrices.json"      # 其中 49 台的 D65 颜色矩阵 (LibRaw colordata; tools/eval/t63/matrices.py)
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
    sensitivity: np.ndarray             # (81, 3), 任意每通道标度 (拟合时按 D65 白平衡)
    _fits: dict = field(default_factory=dict, repr=False)

    def fit(self, light_spec, measured=False):
        """该光源下 根多项式 (6 项) → 线性 sRGB 的系数 (6, 3)。measured: 用实测反射光谱训练 (T64), 否则合成光谱。"""
        L = np.asarray(light_spec, float)
        key = L.tobytes(), bool(measured)
        if key not in self._fits:
            S, T = self.sensitivity, (lights.measured_reflectances if measured else lights.training_reflectances)()
            wb = spectral.illuminant("D65") @ S
            k = 1.0 / (lights.camera_rgb(L) @ np.array([0.2126, 0.7152, 0.0722]))
            X, Y = _root(T * L * k @ S / wb), lights.camera_rgb(T * L) * k
            wx, wy = _root(L * k @ S / wb), lights.camera_rgb(L) * k
            n = X.shape[1]
            G = X.T @ X + 1e-9 * np.trace(X.T @ X) / n * np.eye(n)
            K = np.block([[G, wx[:, None]], [wx[None], np.zeros((1, 1))]])     # 白点精确: 拉格朗日乘子
            self._fits[key] = np.linalg.solve(K, np.vstack([X.T @ Y, wy[None]]))[:n]
        return self._fits[key]

    def observe(self, rgb, light_spec, measured=False):
        """libraw 给出的线性 sRGB → 理想观察者在该光源下会看到的线性 sRGB。"""
        return _root(np.asarray(rgb, float) @ self.to_cam.T) @ self.fit(light_spec, measured)

    def through(self, response, light_spec):
        """响应函数 (线性 sRGB → 三层曝光) 前接相机修正。"""
        return lambda rgb: response(self.observe(rgb, light_spec))


def _matrix_operator():
    """归一敏感度 s (81,) → 该通道的 raw_to_cam 行的前两项 (R、G; 三项和为 1)。white 精确的最小二乘, 与 Adobe 标定矩阵同一含义; 对 s 线性。"""
    D, T = spectral.illuminant("D65"), lights.training_reflectances()
    k = 1.0 / (lights.camera_rgb(D) @ np.array([0.2126, 0.7152, 0.0722]))
    X, w = lights.camera_rgb(T * D) * k, lights.camera_rgb(D) * k
    K = np.block([[X.T @ X, w[:, None]], [w[None], np.zeros((1, 1))]])
    return np.linalg.solve(K, np.vstack([X.T @ (T * D), D[None]]))[:2]        # (2, 81)


def infer(to_cam, known, matrices):
    """T63: 由 RAW 的颜色矩阵推算归一敏感度 (81, 3)。
    先验 = known (机型 → 归一敏感度) 的均值与协方差; 观测 = to_cam (9 个数, 每行和为 1 → 6 个自由), 噪声 = known 中有矩阵的相机上
    "实测敏感度算出的矩阵 − 标定矩阵" 的均值与协方差。高斯条件期望, 无可调参数; 最后去掉负值并重新归一。"""
    A2 = _matrix_operator(); A = np.kron(np.eye(3), A2)                       # 三个通道依次拼接: (6, 243)
    vec = lambda s: np.asarray(s).T.ravel()
    obs = lambda N: np.asarray(N)[:, :2].ravel()
    P = np.stack([vec(s) for s in known.values()]); mu = P.mean(0); C = np.cov(P.T)
    e = np.stack([obs(N) - A @ vec(known[k]) for k, N in matrices.items()])
    G = C @ A.T @ np.linalg.inv(A @ C @ A.T + np.cov(e.T))
    s = np.clip((mu + G @ (obs(to_cam) - e.mean(0) - A @ mu)).reshape(3, -1).T, 0.0, None)
    return s / (spectral.illuminant("D65") @ s)


def raw_to_cam(xyz_to_cam):
    """RAW 的 XYZ → 相机矩阵 (rawpy rgb_xyz_matrix) → 线性 sRGB → 白平衡相机 RGB (行和为 1, 与 libraw 的 cam_xyz_coeff 相同)。"""
    M = np.asarray(xyz_to_cam, float)[:3] @ spectral._SRGB_TO_XYZ
    s = M.sum(1)
    if not np.all(np.isfinite(M)) or np.any(s <= 0) or abs(np.linalg.det(M)) < 1e-9:
        return None
    return M / s[:, None]


@lru_cache(maxsize=1)
def _prior():
    D = spectral.illuminant("D65")
    known = {k: v / (D @ v) for k, v in _table().items()}
    return known, {k: raw_to_cam(np.array(v["xyz_to_cam"], float).reshape(3, 3)) for k, v in json.loads(_MATRICES.read_text()).items()}


def covered(to_cam):
    """颜色矩阵是否落在实测相机的范围内 (马氏距离不超过其中最远的一台)。范围外 (CMY 滤色片、Foveon、部分旧机型) 推算没有验证过, 不用。"""
    P = np.stack([N[:, :2].ravel() for N in _prior()[1].values()])
    C, mu = np.linalg.inv(np.cov(P.T)), P.mean(0)
    dist = lambda x: float((x - mu) @ C @ (x - mu))
    return dist(np.asarray(to_cam)[:, :2].ravel()) <= max(map(dist, P)) * (1 + 1e-9)


def for_raw(path, inferred=True):
    """RAW 文件 → Camera。机型有实测敏感度就用实测 (T61); 没有时由 RAW 自带的颜色矩阵推算 (T63; inferred=False, 或矩阵超出实测范围时返回 None)。
    RAW 没有颜色矩阵 / 日光白平衡系数 (libraw 退回相机白平衡) 时返回 None。"""
    import rawpy
    from . import rawio
    tags = rawio._exif(path)
    model = tags.get("Image Model")
    name = find(model) if model is not None else None
    if name is None and not inferred:
        return None
    with rawpy.imread(str(path)) as raw:
        N, wb = raw_to_cam(raw.rgb_xyz_matrix), np.array(raw.daylight_whitebalance[:3], float)
    if N is None or not np.all(np.isfinite(wb)) or wb.min() <= 0:
        return None
    if name is None:
        if not covered(N):
            return None
        return Camera(f"{str(model or 'RAW').strip()} (推算)", N, infer(N, *_prior()))
    return Camera(name, N, _table()[name])
