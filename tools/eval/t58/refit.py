"""T58: 冲印店颜色常数 (T07 估计器) 在 t46_base 与"按通道独立相纸"上的联合重标 (docs/tasks/T58_LAB_COLOUR_REFIT.md)。
第一步 (胶片段, 每帧一次): GENERATION=t46_base FILMLAB_DATA=… python3 ../t32_epfl_trace.py 目录 场景…
第二步: python3 refit.py 目录 输出.json     —— 只重算扫描段"""
import sys, os, json, glob, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0), str(R0 / "tools/eval")]
TRAIN = ["R1-00-1", "R1-02-3", "R1-04-5", "R1-06-7", "R1-07-8", "R1-26-27", "R1-28-29", "R1-31-32", "R1-33-34"]
HOLD = ["R1-01-2", "R1-03-4", "R1-05-6", "R1-27-28", "R1-30-31", "R1-32-33", "R1-35-36", "R1-20-21", "R1-17-18"]
HUES = [("红", 0), ("黄", 60), ("绿", 120), ("青", 180), ("蓝", 240), ("品红", 300)]


def engine(per_channel):
    from filmlab import generation
    from filmlab.engine import Engine, Params
    from filmlab.recipes import recipe
    wb, corr, rev = generation.GENERATIONS["t46_base"]
    generation.GENERATIONS["_t58"] = (wb, corr + (("paper_channel",) if per_channel else ()), rev)
    for d in (generation.METERING, generation.HIGHLIGHT_RECON, generation.MASK_PLACEMENT, generation.RECON_COLOUR,
              generation.APERTURE_RANGE): d["_t58"] = d.get("t46_base")
    generation.use("_t58")
    return Engine(Params(**{**recipe("cinestill_800t"), "timing": "frame", "roll": None, "grain": 0}))


def timing(eng, cast, const, K=0.0):
    from dataclasses import replace
    t0 = eng._lab_base; off, r = t0.M if t0.M is not None else (np.zeros(3), np.ones(3))
    x = [const[c][0] - const[c][1] * v for c, v in zip("RB", cast)]
    return replace(t0, K=np.asarray(t0.K, float) + K, M=(np.asarray(off) + [x[0], 0.0, x[1]], r))


def load(d, sid, gen="t46_base"):
    """→ 5×5 平滑后抽样的 Dn、真实 Lab、胶片曝光色相 / 彩度、灯旁掩码; 以及 24 px 格子。"""
    from scipy.ndimage import uniform_filter, distance_transform_edt
    import oracle_timing as ot
    z = np.load(glob.glob(f"{d}/{sid}_{gen}*.npz")[0])
    Dn, real, core = z["Dn"], z["real"], z["core"]
    if Dn.ndim == 2: Dn = Dn.reshape(*real.shape)
    ok = np.isfinite(real).all(-1); f = lambda a: np.stack([uniform_filter(np.nan_to_num(a[..., c].astype(float)), 5) for c in range(3)], -1)
    dist = distance_transform_edt(~core) * float(z["px_um"]) if core.any() else np.full(core.shape, 1e9)
    ok = uniform_filter(ok.astype(float), 5) > 0.999; ok &= ~core
    s = (slice(2, None, 4), slice(2, None, 4)); m = ok[s]
    dc, _ = ot.cells(np.where(np.isfinite(real), Dn, np.nan), np.isfinite(real).all(-1))
    rc, _ = ot.cells(real, np.isfinite(real).all(-1))
    raw = z["Dn"].reshape(-1, 3)
    return dict(sid=sid, dn=f(Dn)[s][m], real=ot.lab_lin(f(real)[s][m]), lh=f(z["logH"])[s][m], near=(dist < 500)[s][m],
                dc=dc, rc=ot.lab_lin(rc), mean=raw[np.all(np.isfinite(raw), -1)].mean(0))


def main(d, out):
    import colour, oracle_timing as ot
    from scipy.optimize import least_squares
    F = {s: load(d, s) for s in TRAIN + HOLD}; ALL = TRAIN + HOLD
    from filmlab.engine import LAB_MEASURED_COLOUR as T07
    res = {"const": {"T07": {k: list(v) for k, v in T07.items()}}, "x": {}, "frames": {}, "hue": {}}
    eng = {}
    for pc in (False, True):
        e = engine(pc); eng[pc] = (e, e._lab_base, e._lab_gray)
        for s, f in F.items():
            v = f["mean"] - e._lab_gray; f["cast"] = [float(v[0] - v[1]), float(v[2] - v[1])]
            keep = f["rc"][:, 0] > 5

            def render(x):
                e.scanner.timing = timing(e, [0, 0], {"R": (x[1], 0), "B": (x[2], 0)}, x[0])
                return ot.lab_lin(e.scanner.to_rgb(f["dc"]))
            rs = lambda x: np.nan_to_num((render(x) - f["rc"])[keep].ravel(), nan=50.0)
            res["x"].setdefault(str(pc), {})[s] = least_squares(rs, [0.0, 0, 0], loss="soft_l1", f_scale=5.0).x.tolist()

    def fit(pc, S):
        o = {}
        for j, c in enumerate("RB"):
            b, a = np.polyfit([F[s]["cast"][j] for s in S], [res["x"][str(pc)][s][j + 1] for s in S], 1); o[c] = (float(a), float(-b))
        return o
    for pc, n in ((False, "B"), (True, "D")): res["const"][n + "_train"] = fit(pc, TRAIN); res["const"][n + "_all"] = fit(pc, ALL)
    G0 = np.median(np.concatenate([F[s]["lh"] for s in ALL]), 0)          # 只作色相分组的参照

    def score(pc, s, const):
        e = eng[pc][0]; f = F[s]; e.scanner.timing = timing(e, f["cast"], const)
        M = ot.lab_lin(e.scanner.to_rgb(f["dn"])); R = f["real"]; dE = colour.delta_E(M, R, method="CIE 2000")
        cr, cm = np.hypot(R[:, 1], R[:, 2]), np.hypot(M[:, 1], M[:, 2]); hue = np.degrees(np.arctan2(R[:, 2], R[:, 1]))
        h = {}
        lh = f["lh"] - G0; lh = lh - lh.mean(-1, keepdims=True)
        fh = np.degrees(np.arctan2(np.sqrt(3) * (lh[:, 1] - lh[:, 2]), 2 * lh[:, 0] - lh[:, 1] - lh[:, 2]))
        for n, h0 in HUES:
            m = (np.abs((fh - h0 + 180) % 360 - 180) < 30) & (np.ptp(lh, -1) > 0.1) & (R[:, 0] > 10) & (cr > 5)
            if m.sum() > 100: h[n] = float(np.median(cm[m]) / np.median(cr[m]))
        return dict(all=float(np.median(dE)), near=float(np.median(dE[f["near"]])) if f["near"].sum() > 200 else None, hue=h)
    V = {"A": lambda s: (False, T07), "C": lambda s: (True, T07),
         "B_train": lambda s: (False, res["const"]["B_train"]), "D_train": lambda s: (True, res["const"]["D_train"]),
         "B_loo": lambda s: (False, fit(False, [t for t in ALL if t != s])), "D_loo": lambda s: (True, fit(True, [t for t in ALL if t != s]))}
    for n, g in V.items(): res["frames"][n] = {s: score(g(s)[0], s, g(s)[1]) for s in ALL}
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
    print("常数:", json.dumps(res["const"], ensure_ascii=False))
    A = res["frames"]["A"]; near = [s for s in ALL if A[s]["near"] is not None]
    for n, r in res["frames"].items():
        dd = {s: r[s]["all"] - A[s]["all"] for s in ALL}; w = max(dd, key=dd.get)
        hm = {h: round(float(np.median([r[s]["hue"][h] for s in ALL if h in r[s]["hue"]] or [np.nan])), 2) for h, _ in HUES}
        print(f"{n:8s} 18帧 {np.mean([r[s]['all'] for s in ALL]):.2f} 训练 {np.mean([r[s]['all'] for s in TRAIN]):.2f} 留出 {np.mean([r[s]['all'] for s in HOLD]):.2f} "
              f"灯旁 {np.mean([r[s]['near'] for s in near]):.2f} 最大变差 {w} {dd[w]:+.2f} | 彩度比 {hm}")
    print("逐帧 A / D_loo:", {s: (round(A[s]["all"], 1), round(res["frames"]["D_loo"][s]["all"], 1)) for s in ALL})


if __name__ == "__main__": main(*sys.argv[1:3])
