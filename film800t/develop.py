"""T73 第 3、4 步: 每颗晶体吸收的光子 → 潜影 → 彩色显影 (反应–扩散) → 各层染料。

潜影   晶体吸收的光子数 ~ 泊松(λ), 有效比例 QE; 有效光子 ≥ 4 才能显影。同一类晶体的直径按对数正态分布, λ 与投影面积成正比。
显影   只有带潜影的晶体被还原: d银/dt = k_d · (可显影的银 − 已显影的银) / (1 + 抑制剂浓度 / I50)
成色   每还原 2 个银离子生成 1 个氧化显影剂 (QDI)。QDI 在明胶里扩散, 与成色剂反应 (速率常数由专利实测) 生成染料, 或被亚硫酸盐消耗。
       寿命只有几十毫秒, 所以每一时刻取稳态: D_Q ∂²Q/∂z² − (Σ k_c [成色剂] + k_s [亚硫酸盐]) Q + 源 = 0
抑制   DIR 成色剂与 QDI 反应放出抑制剂; 抑制剂在各层间扩散, 从表面流失到药液里。

单位: 厚度 µm, 时间 s, 面密度 mmol/m², 浓度 mol/L (= mmol/m² ÷ µm)。所有数组最后一维是层 (自上而下)。"""
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.special import gammainc

from . import recipe as R

LOGH_0 = -1.46                       # 5219 官方特性曲线图: 0 档对应的 log H (lx·s) [O]; 档案的 log 曝光轴以 0 档为原点
R_PHOTONS = 4                        # 可显影所需的有效光子数 [L]
QE = .37                             # 吸收的光子里有效的比例 [L: 现代乳剂约 10 个吸收光子 / 颗]
SWELL = 2.3                          # 湿明胶厚 ÷ 干厚 [L, 彩色负片在 38–41 °C 显影液里 2–2.5]


# ---------------------------------------------------------------- 成色剂 --
# (层, 名称, g/m², 作用)。C / M / Y = 生成哪种染料; "+I" = 同时放出抑制剂; "S" = 只消耗 QDI (清除剂)。用量 [P, 样品 200]
COUPLERS = (
    ("快黄", "Y-200", .153, "Y"), ("快黄", "Y-300", .056, "Y"),
    ("慢黄", "Y-100", .628, "Y"), ("慢黄", "DIR-500", .032, "Y+I"),
    ("黄滤光层", "ILS-100", .022, "S"),
    ("快品", "M-100", .033, "M"), ("快品", "M-300", .027, "M"), ("快品", "MC-200", .019, "M"), ("快品", "DIR-400", .002, "M+I"),
    ("中品", "M-200", .088, "M"), ("中品", "MC-200", .048, "M"), ("中品", "DIR-300", .029, "M+I"),
    ("慢品", "M-100", .011, "M"), ("慢品", "M-300", .215, "M"), ("慢品", "MC-200", .129, "M"),
    ("隔层", "ILS-100", .043, "S"),
    ("快青", "C-100", .072, "C"), ("快青", "B-100", .045, "C"), ("快青", "MC-100", .010, "C"), ("快青", "DIR-2", .010, "C+I"), ("快青", "Y-200", .011, "Y"),
    ("中青", "C-100", .072, "C"), ("中青", "B-100", .026, "C"), ("中青", "DIR-100", .038, "C+I"), ("中青", "Y-200", .043, "Y"),
    ("慢青", "C-100", .194, "C"), ("慢青", "B-100", .097, "C"), ("慢青", "MC-100", .011, "C"), ("慢青", "DIR-100", .045, "C+I"),
)
MW = 700.0                           # 成色剂平均分子量 [A, 柯达防扩散成色剂 500–900]
EPS = {"C": 2.6e4, "M": 5.2e4, "Y": 1.8e4}        # 染料峰值摩尔吸光系数 L/(mol·cm) [L]


@dataclass(frozen=True)
class Process:
    """药液 [O: 柯达 ECN-2 Module 7; C-41 见 FORMULAS]"""
    name: str
    agent: str
    dev: float                       # 显影剂 mol/L
    sulfite: float                   # mol/L
    bromide: float                   # mol/L
    ph: float
    celsius: float
    seconds: float


ECN2 = Process("ECN-2", "CD-3", 4.0 / 436.5, 2.0 / 126.04, 1.20 / 102.89, 10.25, 41.1, 180.0)
C41 = Process("C-41", "CD-4", 4.75 / 292.36, 4.25 / 126.04, 1.3 / 102.89, 10.05, 37.8, 195.0)


@dataclass(frozen=True)
class Kinetics:
    """k_d、i50、k_s 由官方 ECN-2 特性曲线与专利的层间效应定, 其余为文献值"""
    k_d: float = .012                # 可显影晶体的还原速率 1/s (ECN-2 条件, 体积等于直径 1 µm 的球的晶体; 其他尺寸 ∝ 1 / 直径 [A])
    i50: float = 1e-3                # 抑制剂使速率减半的浓度 mol/L
    k_s: float = 2e3                 # 亚硫酸盐消耗 QDI 的速率常数 L/(mol·s)
    k_c: float = 1.0e3               # 成色剂分散体与氧化显影剂 L/(mol·s) [P, US 6,015,657 表 IV: 220–6500; US 5,104,776: 1390]
    k_ils: float = 1.0e4             # 隔层清除剂, 比成色剂快约 10 倍 [A]
    d_q: float = 200.0               # QDI 在湿明胶里的扩散系数 µm²/s [L, 小分子 1–3 ×10⁻⁶ cm²/s]
    d_i: float = 2.0                 # 抑制剂的有效扩散系数 µm²/s (被卤化银吸附而变慢) [由官方 MTF 5–20 c/mm 高于 100% 的尺度估计]


def eq_diameter(c):
    """同体积球的直径 (µm)"""
    return c.D if not c.t else (6 / np.pi * c.t * np.pi / 4 * c.D ** 2) ** (1 / 3)


Z_, W_ = np.polynomial.hermite_e.hermegauss(21); W_ = W_ / W_.sum()


def developable(c, lam, sig_q=0.0):
    """平均每颗吸收 lam 个光子时, 可显影晶体所含银占该类总银的比例。
    两种散布都取对数正态: 晶体大小 (λ 正比于投影面积; 按体积加权) 与同尺寸晶体的感光效率 (sig_q, 自然对数)"""
    s = R.SIG_D if c.t else .15; m = 2 * s * s if c.t else 4 * s * s; q = np.exp(m + np.hypot(2 * s, sig_q) * Z_); lam = np.asarray(lam, float); x = np.linspace(-12, 14, 1041); y = (W_ * gammainc(R_PHOTONS, QE * np.exp(x)[:, None] * q)).sum(1)
    return np.interp(np.log(np.maximum(lam, 1e-12)), x, y)


@dataclass
class Film:
    """一种胶片的层叠 (自上而下), 每类晶体的吸收 (每 lx·s、每颗的光子数) 由光子追踪给出"""
    layers: tuple
    couplers: tuple
    absorbed: dict                                # 晶体名 → 每 lx·s 每颗吸收的光子数 (3200 K 中性曝光)
    sig_q: float = 0.0                            # 同尺寸晶体之间感光效率的对数标准差
    fog: float = 0.0                              # 灰雾比例
    load: tuple = (1.0, 1.0, 1.0)                 # 生成青 / 品 / 黄染料的成色剂的摩尔数相对样品 200 (按分子量 MW 折算) 的倍数
    gain: tuple = (1.0, 1.0, 1.0)                 # 每消耗 1 个 QDI 生成的染料 (青 / 品 / 黄): 2 当量成色剂 1, 4 当量 0.5, 再乘产率与吸光系数的误差
    dir: tuple = (1.0, 1.0, 1.0)                  # DIR 成色剂相对样品 200 的倍数 (青 / 品 / 黄层)

    def __post_init__(self):
        self.names = [l.name for l in self.layers]; self.h = np.array([l.um for l in self.layers]) * SWELL
        self.classes = [(i, c) for i, l in enumerate(self.layers) for c in l.crystals if c.record]; self.of = np.array([i for i, _ in self.classes]); self.to_layer = np.zeros((len(self.classes), len(self.layers)))
        self.to_layer[np.arange(len(self.classes)), self.of] = 1.0; self.speed = np.array([1.0 / eq_diameter(c) for _, c in self.classes])                   # 还原速率 ∝ 1 / 直径
        d = {}
        for l, _, g, k in self.couplers: q = (self.names.index(l), k); d[q] = d.get(q, 0.0) + g / MW * 1e3 * (1.0 if k == "S" else self.dir["CMY".index(k[0])] if k.endswith("+I") else self.load["CMY".index(k[0])])               # mmol/m²
        self.pairs = list(d); self.c0 = np.array([d[q] for q in self.pairs])

    def silver(self, H):
        """H: dict 晶体名 → 曝光 (lx·s, 任意形状) → (…, 晶体类) 可显影的银 mmol/m²"""
        return np.stack([c.ag / R.M_AG * 1e3 * (self.fog + (1 - self.fog) * developable(c, self.absorbed[c.name] * H[c.name], self.sig_q)) for _, c in self.classes], -1)


def solve_tri(a, b, c, d):
    """三对角方程 (最后一维); a 下, b 主, c 上"""
    n = b.shape[-1]; cp, dp = np.empty(np.broadcast_shapes(b.shape, d.shape)), np.empty(np.broadcast_shapes(b.shape, d.shape)); cp[..., 0] = c[..., 0] / b[..., 0]; dp[..., 0] = d[..., 0] / b[..., 0]
    for i in range(1, n): m = b[..., i] - a[..., i] * cp[..., i - 1]; cp[..., i] = c[..., i] / m; dp[..., i] = (d[..., i] - a[..., i] * dp[..., i - 1]) / m
    for i in range(n - 2, -1, -1): dp[..., i] -= cp[..., i] * dp[..., i + 1]
    return dp


def develop(film, S, k: Kinetics, p: Process = ECN2, steps=45, lateral=None):
    """S: (…, 晶体类) 可显影的银 mmol/m² → dict(dye (3 种染料 C M Y, …) mmol/m², silver 已显影的银 (…, 类), inhibitor (…, 层), coupler (对, …))。
    lateral: 对抑制剂场做横向扩散的函数 (场, σ² µm²) → 场; 整图时用。"""
    r = rates(k, p); dt = p.seconds / steps; h = film.h; nl = len(h); f = S.dtype; shape = S.shape[:-1]; one = np.ones(shape + (nl,), f); M = film.to_layer.astype(f)
    A = np.zeros_like(S); I = np.zeros(shape + (nl,), f); dye = np.zeros((3,) + shape, f); C = [np.full(shape, c, f) for c in film.c0]; g = 1 / ((h[1:] + h[:-1]) / 2); up = np.r_[0, g].astype(f); dn = np.r_[g, 0].astype(f)
    kd = (r.k_d * film.speed).astype(f); hs = p.sulfite * r.k_s; t = 0.0; hf = h.astype(f); arrive = np.cumsum(h) ** 2 / (2 * 200.0)
    b = (1 + dt * r.d_i * (up + dn + np.r_[2 / h[0], np.zeros(nl - 1)]) / h).astype(f); ai, ci = (-dt * r.d_i * up / np.r_[1, h[:-1]]).astype(f), (-dt * r.d_i * dn / np.r_[h[1:], 1]).astype(f)
    for _ in range(steps):
        t += dt; wet = np.clip((t - dt / 2 - arrive) / dt + .5, 0, 1).astype(f)                             # 显影剂渗到该层的时间 L²/2D
        g_i = (wet / (1 + I / hf / f.type(r.i50)))[..., film.of]; dA = (S - A) * (1 - np.exp(-kd * dt * g_i)); A += dA; src = (dA @ M) / f.type(2 * dt)
        K = one * f.type(hs)
        for (i, q), c in zip(film.pairs, C): K[..., i] += f.type((r.k_ils if q == "S" else r.k_c) / h[i]) * c                                   # 1/s
        Q = solve_tri(-f.type(r.d_q) * up * one, f.type(r.d_q) * (up + dn) + K * hf, -f.type(r.d_q) * dn * one, src)                             # 源 mmol/m²/s ÷ (µm/s) = mol/L
        for j, (i, q) in enumerate(film.pairs):
            use = C[j] * (1 - np.exp(-f.type((r.k_ils if q == "S" else r.k_c) * dt) * Q[..., i])); C[j] = C[j] - use
            if q != "S": m = "CMY".index(q[0]); dye[m] += f.type(film.gain[m]) * use         # 1 个 QDI (= 2 个银) → 1 个染料 (2 当量成色剂)
            if q.endswith("+I"): I[..., i] += use
        I = solve_tri(ai * one, b * one, ci * one, I)
        if lateral is not None: I = lateral(I, 2 * dt * r.d_i)
    return dict(dye=dye, silver=A, inhibitor=I, coupler=np.stack(C))


def rates(k: Kinetics, p: Process):
    """药液条件 → 实际速率 (相对 ECN-2 标准)"""
    return k if p.name == "ECN-2" else replace(k, **PROCESS_FACTORS[p.name](k, p))


PROCESS_FACTORS = {}


def density(out):
    """染料 mmol/m² → 峰值密度 (…, C M Y): 1 mmol/m² = 1e-7 mol/cm², D = ε·c·l = ε × 1e-4 × (mmol/m²)"""
    return np.stack([out["dye"][i] * 1e-4 * EPS[q] for i, q in enumerate("CMY")], -1)
