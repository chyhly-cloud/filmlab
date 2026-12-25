"""T65 第二轮: 冷暖 / 绿品红两轴的校色 (四个常数) 与现行 R-G / B-G 写法。盲测 6 帧。
python3 axes.py 带修正目录(18 帧) refit.json 盲测目录      盲测目录里先用 CAMERA=1 GENERATION=t64_base t32_epfl_trace.py 存好 R1-21-22 R1-23-24 R1-25-26"""
import json, os, sys, warnings, zlib
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0), str(R0 / "tools/eval"), str(R0 / "tools/eval/t58")]
from refit import HOLD, TRAIN, load, timing          # noqa: E402
GEN, ALL = "t64_base", TRAIN + HOLD
BOX, TUBE = ("R1-29-30", "R1-34-35", "R1-24-25"), ("R1-21-22", "R1-23-24", "R1-25-26")
A = np.array([[1.0, -1.0], [-0.5, -0.5]]); AI = np.linalg.inv(A)          # (R-G, B-G) → (冷暖 I = R-B, 绿品红 M = G-(R+B)/2)


def fit_axes(C, Y):
    """→ [(a, k), …] 每轴 校正 = a - k·偏色。C, Y: (n, 2) 的 (R-G, B-G)。"""
    Z, W = C @ A.T, Y @ A.T; return [(float(p[1]), float(-p[0])) for p in (np.polyfit(Z[:, j], W[:, j], 1) for j in (0, 1))]


def pred_axes(k, C): Z = np.atleast_2d(C) @ A.T; return np.stack([k[j][0] - k[j][1] * Z[:, j] for j in (0, 1)], -1) @ AI.T


def pred_diag(k, C): C = np.atleast_2d(C); return np.stack([k[c][0] - k[c][1] * C[:, j] for j, c in enumerate("RB")], -1)


def box(sid):
    """空灯箱: 不配准, 中央 40% × 40% 平均 → (整帧平均 Dn, 中央 Dn, 中央扫描线性 RGB, 两边中央的不均匀度)。"""
    import colour, oracle_timing as ot, pair_compare as pc
    from PIL import Image
    from filmlab import camera
    from filmlab.engine import Engine, Params
    from filmlab.rawio import film_metering
    from filmlab.recipes import recipe
    rawp, scan, bias = ot.sources(sid); rgb = pc.load_digital(rawp, 1400)[0]; seed = zlib.crc32(sid.encode()) % 1000; m, _ = film_metering(rgb, rng=np.random.default_rng(seed), bias_ev=bias)
    e = Engine(Params(**{**recipe("cinestill_800t"), "camera": camera.for_raw(rawp), "timing": "frame", "roll": None, "frame": seed % 36, "grain": 0})); sc = {}; e.scan(e.develop_negative(m), trace=sc)
    real = Image.open(scan).convert("RGB"); real.thumbnail((1600, 1600)); real = colour.models.eotf_sRGB(np.asarray(real, float) / 255)
    c = lambda a: a[int(a.shape[0] * .3):int(a.shape[0] * .7), int(a.shape[1] * .3):int(a.shape[1] * .7)].reshape(-1, 3); D, R = sc["Dn"], real
    return D.reshape(-1, 3).mean(0), c(D).mean(0), c(R).mean(0), c(D).std(0), c(R).std(0) / c(R).mean(0)


def main(cam, js, blind):
    import oracle_timing as ot
    from scipy.optimize import least_squares
    from filmlab import generation
    from filmlab.engine import LAB_MEASURED_COLOUR as T07, Engine, Params
    from filmlab.recipes import recipe
    generation.use(GEN); e = Engine(Params(**{**recipe("cinestill_800t"), "timing": "frame", "roll": None, "grain": 0})); X = json.load(open(js))["x"]
    cast = lambda m: (lambda v: np.array([v[0] - v[1], v[2] - v[1]]))(m - e._lab_gray)
    C = np.array([cast(load(cam, s, GEN)["mean"]) for s in ALL]); Y = np.array([X[f"cam/{s}"][1:] for s in ALL]); k = fit_axes(C, Y)
    kd = {c: (lambda p: (float(p[1]), float(-p[0])))(np.polyfit(C[:, j], Y[:, j], 1)) for j, c in enumerate("RB")}; print("两轴常数 (a, k): 冷暖", np.round(k[0], 4), "绿品红", np.round(k[1], 4))

    def solve(dc, target):
        rs = lambda x: (setattr(e.scanner, "timing", timing(e, [0, 0], {"R": (x[1], 0), "B": (x[2], 0)}, x[0])), np.nan_to_num((ot.lab_lin(e.scanner.to_rgb(dc)) - target).ravel(), nan=50.0))[1]
        q = least_squares(rs, [0.0, 0, 0], loss="soft_l1", f_scale=5.0); return q.x, float(np.sqrt((rs(q.x) ** 2).mean()))
    rows = []
    for s in BOX:
        m, d, r, sd, sr = box(s); x, res = solve(d[None], ot.lab_lin(r[None])); rows.append((s, cast(m), x)); print(f"{s} 空灯箱: 模型中央 Dn 起伏 {np.round(sd, 3)} 扫描起伏 {np.round(sr, 3)} 扫描 Lab {np.round(ot.lab_lin(r[None])[0], 1)} 拟合残差 {res:.2f}")
    for s in TUBE:
        if not os.path.exists(f"{blind}/{s}_{GEN}.npz"): print(s, "没有存档 (配准失败)"); continue
        f = load(blind, s, GEN); keep = f["rc"][:, 0] > 5; x, res = solve(f["dc"][keep], f["rc"][keep]); rows.append((s, cast(f["mean"]), x)); print(f"{s} O1 残差 {res:.2f}")
    C6 = np.array([r[1] for r in rows]); Y6 = np.array([r[2][1:] for r in rows]); P = {"T07 现行": pred_diag(T07, C6), "现行轴重测": pred_diag(kd, C6), "只用 18 帧平均": np.repeat(Y.mean(0)[None], len(rows), 0), "两轴": pred_axes(k, C6)}
    for i, r in enumerate(rows): print(f"{r[0]} 偏色 {np.round(r[1], 3)} 实际 K {r[2][0]:+.3f} R {Y6[i, 0]:+.3f} B {Y6[i, 1]:+.3f} | " + "  ".join(f"{n} {p[i, 0]:+.3f}/{p[i, 1]:+.3f}" for n, p in P.items()))
    for n, p in P.items(): d = (p - Y6) ** 2; print(f"{n:12s} 6 帧总 RMSE {np.sqrt(d.sum(1).mean()):.4f} (R {np.sqrt(d[:, 0].mean()):.4f} B {np.sqrt(d[:, 1].mean()):.4f})  三个空灯箱 {np.sqrt(d[:3].sum(1).mean()):.4f}")


if __name__ == "__main__": main(*sys.argv[1:4])
