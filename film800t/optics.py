"""T73 第 1、2 步: 单颗晶体的光学常数 → 光子追踪 → 各层的直接曝光、光晕、径向分布。"""
import ctypes, os, subprocess, tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import recipe as R

HERE = Path(__file__).resolve().parent
NC, NQ = 101, 2049
NPSI, NDIR = 46, 160 * 16 * 2                      # 与 transport.c 的方向表一致
EDGES = np.r_[np.arange(0, 60, .5), np.arange(60, 3000, 10.0), 3000.0]          # µm: 近处 0.5 (MTF), 远处 10 (光晕)
D_ = ctypes.c_double; PD = np.ctypeslib.ndpointer(np.float64, flags="C"); PI = np.ctypeslib.ndpointer(np.int32, flags="C")


@lru_cache(1)
def lib():
    so = Path(tempfile.gettempdir()) / f"film800t_{os.getuid()}_{int((HERE / 'transport.c').stat().st_mtime)}.so"
    if not so.exists():
        tmp = so.with_suffix(f".{os.getpid()}"); subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-shared", "-fPIC", "-o", str(tmp), str(HERE / "transport.c"), "-lm"], check=True); os.replace(tmp, so)
    L = ctypes.CDLL(str(so)); L.plate_table.argtypes = [D_] * 7 + [PD] * 4; L.plate_table.restype = None; L.plate_cdf.argtypes = [D_] * 7 + [PD] * 2; L.plate_cdf.restype = None
    L.trace.argtypes = [ctypes.c_int, PD, PD, PD, ctypes.c_int, PI] + [PD] * 7 + [ctypes.c_int, PI, PD, PD, PD, ctypes.c_int, D_, D_, D_, D_, D_, D_, ctypes.c_long, ctypes.c_uint64, ctypes.c_int, PD, PD, PD, PD]; return L


def plate(D, t, nc, ng, lam, sig=R.SIG_D):
    o = [np.zeros(NC) for _ in range(4)]; lib().plate_table(D, sig, t, nc.real, nc.imag, ng, lam, *o); return dict(zip(("sca", "abs", "ext_optical", "g"), o))


@lru_cache(512)
def plate_dir(D, t, nc, ng, lam, sig=R.SIG_D):
    """散射方向的累积分布表 (NPSI, NDIR) 与散射效率随 cosψ (NC 个等分点)"""
    c, q = np.zeros((NPSI, NDIR)), np.zeros(NPSI); lib().plate_cdf(D, sig, t, nc.real, nc.imag, ng, lam, c, q); x = np.linspace(0, 1, NC); return c, np.interp(np.arccos(x), np.linspace(0, np.pi / 2, NPSI), q)


def mie(x, m, nang=721):
    """Bohren–Huffman: 尺寸参数 x, 相对折射率 m → Q_ext, Q_sca, 各角度的散射强度 (cosθ 由 1 到 −1 按角度等分)"""
    n = int(x + 4 * x ** (1 / 3) + 2); mx = m * x; nm = int(max(n, abs(mx)) + 16); d = np.zeros(nm + 1, complex)
    for i in range(nm, 0, -1): d[i - 1] = i / mx - 1 / (d[i] + i / mx)
    psi0, psi1, chi0, chi1 = np.cos(x), np.sin(x), -np.sin(x), np.cos(x); mu = np.cos(np.linspace(0, np.pi, nang)); pi0, pi1 = np.zeros(nang), np.ones(nang); S1 = np.zeros(nang, complex); S2 = S1.copy(); ext = sca = 0.0
    for k in range(1, n + 1):
        psi = (2 * k - 1) * psi1 / x - psi0; chi = (2 * k - 1) * chi1 / x - chi0; xi, xi1 = psi - 1j * chi, psi1 - 1j * chi1
        a = ((d[k] / m + k / x) * psi - psi1) / ((d[k] / m + k / x) * xi - xi1); b = ((m * d[k] + k / x) * psi - psi1) / ((m * d[k] + k / x) * xi - xi1)
        ext += (2 * k + 1) * (a + b).real; sca += (2 * k + 1) * (abs(a) ** 2 + abs(b) ** 2); tau = k * mu * pi1 - (k + 1) * pi0; f = (2 * k + 1) / (k * (k + 1)); S1 += f * (a * pi1 + b * tau); S2 += f * (a * tau + b * pi1)
        pi0, pi1 = pi1, ((2 * k + 1) * mu * pi1 - (k + 1) * pi0) / k; psi0, psi1, chi0, chi1 = psi1, psi, chi1, chi
    return 2 / x ** 2 * ext, 2 / x ** 2 * sca, (abs(S1) ** 2 + abs(S2) ** 2) / 2


def sphere(D, nc, ng, lam, sig=.15):
    """球形晶体 (直径对数正态): 按面积平均的 Q_sca, Q_abs 与 cosθ 的逆分布表"""
    th = np.linspace(0, np.pi, 721); z = np.linspace(-2, 2, 9); w = np.exp(-z ** 2 / 2); d = D * np.exp(sig * z + 1.5 * sig ** 2); I = np.zeros(721); qs = qa = 0.0; w /= w.sum()
    for a, b in zip(d, w): e, s, i = mie(np.pi * a * ng / lam, nc / ng); qs += b * s; qa += b * (e - s); I += b * i * a ** 0
    p = I * np.sin(th); c = np.r_[0, np.cumsum((p[1:] + p[:-1]) / 2)]; c /= c[-1]; return qs, qa, np.interp(np.linspace(0, 1, NQ), c, np.cos(th))


BANDS = {"R": (565, 740), "G": (470, 620), "B": (380, 530)}           # 每种增感染料的光谱范围 (nm); 范围外是晶体本身或杂散吸收
LAM = np.arange(400, 721, 20)                                         # 追踪的波长 (nm)


CHART_END = {"R": 680.0, "G": 600.0, "B": 530.0}                        # 官方光谱感光度曲线在长波侧的最后一点 (nm) [O]
KT_LN10 = 8.617e-5 * 296 * np.log(10)                                   # eV, 室温


@lru_cache(64)
def official_sensitivity(tail="kT", edge=0.0):
    """柯达 5219 官方光谱感光度 [O] → (波长 nm, (81, 3) 按光子计的相对灵敏度 R G B, 各自峰值 1)。
    官方图到 680 / 600 / 530 nm 为止。之后 tail = "kT": 吸收边的玻尔兹曼尾, 每低 kT ln10 能量降 10 倍 (红端 0.44 / 10 nm, 与官方曲线末端实测斜率 0.44 相同); "archive": 档案里的外推 (0.34 → 0.19 / 10 nm, 越来越缓)"""
    from filmlab.stocks import WAVELENGTHS as W, load_stock
    s = 10.0 ** load_stock("kodak_vision3_500t").log_sensitivity / W[:, None]
    if tail == "kT":
        for c, q in enumerate("RGB"): e = CHART_END[q]; o = W > e; s[o, c] = np.interp(e, W, s[:, c]) * 10.0 ** (-(1239.84 / e - 1239.84 / W[o]) / KT_LN10)
    if edge: x = np.clip((W - 640.0) / 30, 0, 1); s[:, 0] = np.interp(W - edge * x * x * (3 - 2 * x), W, s[:, 0])                # 红层长波边平移 edge nm (读图误差)
    return W, s / s.max(0)


def dye_cross_section(record, shape=None):
    """增感染料每分子的吸收截面 (nm², 自然对数) 随波长: 形状取官方光谱感光度 (或 shape 修正后), 积分由振子强度定 (∫ε dν̃ = 2.315e8·f)。"""
    w, s = official_sensitivity(); y = s[:, "RGB".index(record)] * ((w >= BANDS[record][0]) & (w <= BANDS[record][1])); y = y if shape is None else y * np.interp(w, *shape); nu = 1e7 / w
    return w, y * 2.315e8 * R.DYE_F / abs(np.trapezoid(y, nu)) * 3.823e-21 * 1e14


def crystal_index(c, lam, a_dye):
    """复折射率: 虚部使薄板的吸收等于 (两面的染料, 按晶面处的场强) + (晶体本身)。a_dye = 两面染料在均匀场里的吸收 (自然对数)"""
    n, ng = R.n_agbr(lam), R.n_gel(lam); k = R.alpha_intrinsic(lam, c.iodide) * lam / (4 * np.pi)
    if a_dye <= 0: return complex(n, k)
    kc = 2 * np.pi * n / lam; r = (n - ng) / (n + ng); e = np.exp(1j * kc * c.t); den = 1 - r ** 2 * e ** 2; T = (1 - r ** 2) * e / den; Rr = -r + (2 * ng / (n + ng)) / den * r * e ** 2 * (2 * n / (n + ng))
    want = a_dye * .5 * (abs(1 + Rr) ** 2 + abs(T) ** 2)                 # 晶面切向场强的平均
    def ab(k_): q = complex(n, k_); kq = 2 * np.pi * q / lam; rr = (q - ng) / (q + ng); e = np.exp(1j * kq * c.t); den = 1 - rr ** 2 * e ** 2; T = (1 - rr ** 2) * e / den; b = -rr + (2 * ng / (q + ng)) / den * rr * e ** 2 * (2 * q / (q + ng)); return 1 - abs(T) ** 2 - abs(b) ** 2
    target = 1 - np.exp(-want) + ab(k); lo, hi = 0.0, 1.0
    for _ in range(50): m = (lo + hi) / 2; lo, hi = (m, hi) if ab(m) < target else (lo, m)
    return complex(n, (lo + hi) / 2)


def absorptance(t, nc, ng, lam):
    """薄板的吸收随 cosψ (NC 个等分点, 两偏振平均): 1 − |T|² − |R|²"""
    c = np.maximum(np.linspace(0, 1, NC), .1); s2 = 1 - c ** 2; k0 = 2 * np.pi / lam; kg = k0 * ng * c; kc = k0 * np.sqrt(nc ** 2 - ng ** 2 * s2 + 0j); e = np.exp(1j * kc * t); o = 0
    for r in ((kc - kg) / (kc + kg), (nc ** 2 * kg - ng ** 2 * kc) / (nc ** 2 * kg + ng ** 2 * kc)): den = 1 - r ** 2 * e ** 2; o = o + .5 * np.maximum(0, 1 - abs((1 - r ** 2) * e / den) ** 2 - abs(r * (1 - e ** 2) / den) ** 2)
    return o


@lru_cache(1)
def mask_density():
    """5219 官方最低密度 [O] 拆分 → (波长, 品色遮罩密度, 黄色遮罩密度, dict)。
    最低密度 = 中性底 a + 灰雾 q·(青 + 品 + 黄) + 遮罩; a、q 由 680–780 nm (只有青灰雾) 定, 品、黄灰雾取与青相同。
    540 nm 以上余量全归品色遮罩 (在红层), 以下按偶氮染料的一般形状外推 [A], 其余归黄色遮罩 (在绿层)。"""
    from filmlab.stocks import WAVELENGTHS as W, load_stock
    s = load_stock("kodak_vision3_500t"); C = s.dye_density; ir = W >= 680; a, q = np.linalg.lstsq(np.c_[np.ones(ir.sum()), C[ir, 0]], s.base_density[ir], rcond=None)[0]
    r = np.maximum(s.base_density - a - q * C.sum(1), 0); top = r[(W >= 540) & (W <= 580)].mean(); M = np.where(W >= 540, r, top * np.interp(W, [400, 440, 460, 480, 500, 520, 540], [.30, .30, .32, .42, .60, .80, r[W == 540][0] / top]))
    M = np.where(W >= 690, 0, M); return W, M, np.maximum(r - M, 0) * (W < 540), dict(base=float(a), fog=float(q))


def filter_alpha(layer, lam, stack=None, masks=True):
    """溶解吸收 (1/µm, 自然对数)。黄滤光染料 [A]: 440 nm 处密度 0.75, 500 nm 以上透明; 只影响蓝光。带色成色剂按用量分到各层"""
    a = .75 * np.log(10) / layer.um / (1 + np.exp((lam * 1000 - 490) / 9)) if layer.filter == "yellow" else 0.0
    if masks and layer.mask and stack is not None:
        w, M, Y, _ = mask_density(); tot = sum(l.mask[1] for l in stack if l.mask and l.mask[0] == layer.mask[0]); a += float(np.interp(lam * 1000, w, M if layer.mask[0] == "M" else Y)) * np.log(10) * layer.mask[1] / tot / layer.um
    return a


ABSORBER = {"R": (655., 58., 25.), "G": (545., 45., 25.), "B": (440., 45., 35.)}
# 可溶性吸收染料 (清晰度染料): 峰位、短波半宽、长波半宽 nm; 均匀分布在各层, 冲洗时溶掉。R 的峰位与短波半宽 [P, EP 0,246,553 表 II: 峰 630–682, 600 nm 处为峰值的 0.33–0.79];
# 长波半宽 [L/A: 五次甲川染料长波边陡, 溶液里 16–20 nm, 明胶里变宽]; G、B [A, 同类短链染料]


def absorber_alpha(density, lam, stack):
    """density: dict R / G / B → 峰值密度 (垂直穿过整个乳剂), 可另给 "shape" (同 ABSORBER 的格式)。→ 1/µm (自然对数), 各层相同"""
    sh = {**ABSORBER, **density.get("shape", {})}; o = 0.0
    for q in "RGB": c, lo, hi = sh[q]; x = lam * 1000 - c; o += density.get(q, 0.0) * np.exp(-np.log(2) * (x / (lo if x < 0 else hi)) ** 2)
    return o * np.log(10) / sum(l.um for l in stack)


def rough_factor(D, rough):
    """三维晶体的散射相对同体积球: 小晶体 1 (V2, US 4,693,964: 18 个数给出 0.93), 2.2 µm 处取满 rough (V1, US 4,439,520), 之间按 log D 内插"""
    return 1 + (rough - 1) * float(np.clip(np.log(D / .6) / np.log(2.2 / .6), 0, 1))


def trace(lam_nm, photons=1_000_000, seed=1, *, stack=R.STACK, base_um=R.BASE_UM, shrink=R.SHRINK, plate_rho=0.0, shapes=None, dye_scale=1.0, cos0=1.0, sig=R.SIG_D, scat=1.0, n_top=1.0, n_bot=1.0, n_base=R.N_BASE, absorb=None, masks=True, layering=None, base_density=0.0, absorber=None, impurity=0.0, rough=1.0):
    """一个波长 → dict(names, record, hist (类型, 直接 / 返回, 半径), escape, angle)。hist 归一为 "每个进入乳剂的光子"。
    absorb: 各层另加的溶解染料吸收 (1/µm, 自然对数), 长度 = 层数; n_top / n_bot: 片外介质;
    impurity: 平板乳剂里非平板晶体占投影面积的比例 (体积与平板晶体相同, 只散射); rough: 大颗粒三维晶体的散射倍数"""
    lam = lam_nm / 1000; ng = R.n_gel(lam); rho = R.dye_per_nm2()[0]; P, S, X = [], [], []
    for il, l in enumerate(stack):
        for c in l.crystals:
            w, x = dye_cross_section(c.record, (shapes or {}).get(c.record)) if c.record else (np.array([0, 1e4]), np.zeros(2)); x = float(np.interp(lam_nm, w, x)) * dye_scale * (layering or R.LAYERING)[c.record]
            if c.t:
                nc = crystal_index(c, lam, 2 * rho * x * R.DYE_ORIENT); cdf, qs = plate_dir(c.D, c.t, nc, ng, lam, sig); N = R.number_density(c); d3 = (1.5 * c.D ** 2 * c.t) ** (1 / 3); r3 = d3 ** 2 / c.D ** 2; f3 = impurity / (r3 * (1 - impurity) + impurity)       # 非平板晶体的个数比例
                P.append((il, N * (1 - f3) * np.exp(R.SIG_D ** 2 - sig ** 2), c.D, sig, c.t, cdf.ravel(), qs * scat, absorptance(c.t, nc, ng, lam), c))
                if f3 > 0: q3, _, mu = sphere(d3, complex(R.n_agbr(lam), 0), ng, lam); X.append((il, q3 * rough_factor(d3, rough) * N * f3 * np.pi / 4 * d3 ** 2 / l.um, 0.0, mu, R.Crystal("杂 " + c.name, "", d3, 0, 0, 0)))
            else:
                k = (6 / c.D * rho * x + R.alpha_intrinsic(lam, c.iodide)) * lam / (4 * np.pi); qs, qa, mu = sphere(c.D, complex(R.n_agbr(lam), k), ng, lam); a = R.number_density(c) * np.pi / 4 * c.D ** 2 / l.um; S.append((il, qs * a * rough_factor(c.D, rough), qa * a, mu, c))
    S += X; h = np.array([l.um for l in stack] + [base_um]); n = np.array([ng] * len(stack) + [n_base]); al = np.array([filter_alpha(l, lam, stack, masks) for l in stack] + [base_density * np.log(10) / base_um]) + (0.0 if absorb is None else np.r_[absorb, 0.0]) + (np.r_[np.full(len(stack), absorber_alpha(absorber, lam, stack)), 0.0] if absorber else 0.0); f = lambda j: np.array([p[j] for p in P], float); cat = lambda v: np.concatenate(v) if v else np.zeros(1); nb = len(EDGES) - 1; H = np.zeros((len(P) + len(S), 2, nb + 1)); esc, ang = np.zeros(4), np.zeros(90)
    lib().trace(len(h), h, n, al, len(P), np.array([p[0] for p in P], np.int32), *[f(j) for j in range(1, 5)], cat([p[5] for p in P]), cat([p[6] for p in P]), cat([p[7] for p in P]), len(S), np.array([s[0] for s in S], np.int32), np.array([s[1] for s in S]), np.array([s[2] for s in S]), cat([s[3] for s in S]), NQ, lam, shrink, plate_rho, cos0, n_top, n_bot, photons, seed, nb, EDGES, H, esc, ang)
    cs = [p[-1] for p in P] + [s[-1] for s in S]; return dict(lam=lam_nm, names=[c.name for c in cs], record=[c.record for c in cs], hist=H / photons, escape=esc / photons, angle=ang / photons)


def mtf(hist, f, exact=False):
    """径向吸收分布 (各环的光子数) → 频率 f (c/mm) 处的 MTF (环内均匀, 零阶 Hankel 变换)"""
    from scipy.special import j1
    r = EDGES; k = 2 * np.pi * np.asarray(f, float)[:, None] / 1000; F = lambda x: np.where(x > 0, x * j1(k * x) / k, 0.0); a = 2 * (F(r[1:]) - F(r[:-1])) / (r[1:] ** 2 - r[:-1] ** 2); return a @ hist[:-1] / hist.sum()


RECORDS = "RGB"


def _solve_job(a):
    lam, photons, shapes, kw = a; r = trace(lam, photons, seed=lam, shapes=shapes, **kw); return r


def solve(photons=200_000, rounds=4, wl=tuple(range(400, 741, 20)), procs=4, verbose=False, edge=0.0, **kw):
    """全部波长的追踪, 染料光谱形状自洽: 迭代到 "快层每颗晶体的直接吸收" 随波长的形状 = 官方光谱感光度 (吸收总量由染料分子数与振子强度固定, 不动)。
    → dict(wl, names, record, hist (波长, 类型, 直接 / 返回, 半径), escape, angle, shapes)"""
    from multiprocessing import Pool
    W, s = official_sensitivity(edge=edge); shapes = None; wl = np.array(wl)
    with Pool(procs) as p:
        for k in range(rounds):
            out = p.map(_solve_job, [(int(l), photons if k == rounds - 1 else photons // 4, shapes, kw) for l in wl], chunksize=1); H = np.array([o["hist"] for o in out]); rec = out[0]["record"]; new = {}; err = []
            for c, q in enumerate(RECORDS):
                fast = out[0]["names"].index({"R": "快青", "G": "快品", "B": "快黄-平板"}[q]); got = H[:, fast, 0].sum(1); want = np.interp(wl, W, s[:, c]); band = (wl >= BANDS[q][0]) & (wl <= BANDS[q][1]) & (want > 1e-3); g, w_ = got / got[band].max(), want / want[band].max(); err.append(float(np.abs(g - w_)[band].max()))
                ratio = np.clip(np.where(g > 1e-4, w_ / np.maximum(g, 1e-4), 1), .2, 5) ** .8; old = np.interp(wl[band], *(shapes[q] if shapes else (np.array([0., 1e4]), np.ones(2)))); new[q] = (wl[band].astype(float), old * ratio[band])
            if verbose: print("第", k + 1, "轮, 光谱形状最大差 R G B", np.round(err, 3), flush=True)
            if k < rounds - 1: shapes = new
    return dict(wl=wl, names=out[0]["names"], record=rec, hist=H, escape=np.array([o["escape"] for o in out]), angle=np.array([o["angle"] for o in out]), shapes=shapes, spectral_error=err)
