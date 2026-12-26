"""T77: 旧存档换成 T72 的配准后, 按 T59/T68 的指标重判。每帧灯旁的有效采样点数一并给出。
    FILMLAB_DATA=… python3 tools/eval/t77/judge.py 基准目录 候选目录 …"""
import glob, sys, warnings
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, label, uniform_filter
warnings.filterwarnings("ignore"); R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0 / "tools/eval"), str(R0)]
import colour, oracle_timing as ot, register_dense as rd                                                                       # noqa: E402

JUDGE = ["R1-00-1", "R1-01-2", "R1-02-3", "R1-04-5", "R1-05-6", "R1-06-7"]; REPORT = ["R1-03-4", "R1-07-8"]; CLEAN = [s for s in JUDGE if s not in ("R1-04-5", "R1-06-7")]
RINGS = [(130, 200), (200, 300)]; SIZES = [(0, 40), (40, 80), (80, 160), (160, 1e9)]


def reals(sid, z):
    _, r, _ = rd.pair(sid); G = np.load(f"{ot.GEO}/dense_{sid}.npz"); q = rd.sample(colour.models.eotf_sRGB(r), G["map"]).astype(np.float32); return {"单应 (旧)": z["real"], "新配准 + 有效区 (主)": np.where(G["valid"][..., None], q, np.nan), "新配准, 不加有效区": q}


def one(real, out, core, px):
    """→ 逐灯 (尺寸档, 环 × (真实, 模型) × RGB), 全图 ΔE, 灯旁 ΔE, 灯旁点数, 灯旁 (模型 − 真实) Lab 中位。同 t59/judge.py"""
    lab, n = label(core, np.ones((3, 3))); dist, ix = distance_transform_edt(~core, return_indices=True); own = lab[ix[0], ix[1]]; dist = dist * px; area = np.bincount(lab.ravel(), minlength=n + 1); o = np.argsort(own.ravel()); st = np.searchsorted(own.ravel()[o], np.arange(n + 2)); rr, oo, dd = real.reshape(-1, 3)[o], out.reshape(-1, 3)[o], dist.ravel()[o]; res = []
    for k in range(1, n + 1):
        s = slice(st[k], st[k + 1]); r, m, d = rr[s], oo[s], dd[s]; ok = np.isfinite(r).all(-1); r, m, d = r[ok], m[ok], d[ok]; far = (d > 450) & (d < 700)
        if far.sum() < 40: continue
        b = [np.median(a[far], 0) for a in (r, m)]
        if b[0].max() > .25: continue
        D = 2 * np.sqrt(area[k] * px * px / np.pi); v = [[np.median(r[q], 0) - b[0], np.median(m[q], 0) - b[1]] if q.sum() >= 4 else np.full((2, 3), np.nan) for a, c in RINGS for q in [(d >= a) & (d < c)]]; res.append((next(i for i, (a, c) in enumerate(SIZES) if a <= D < c), v))
    f = lambda a: ot.lab_lin(np.stack([uniform_filter(np.nan_to_num(a[..., c].astype(float)), 5) for c in range(3)], -1)[2::4, 2::4]); ok = ((uniform_filter(np.isfinite(real).all(-1).astype(float), 5) > .999) & ~core)[2::4, 2::4]
    A, B = f(out), f(real); dE = colour.delta_E(A, B, method="CIE 2000"); near = ok & (dist[2::4, 2::4] < 500); return res, float(np.median(dE[ok])), float(np.median(dE[near])) if near.sum() else np.nan, int(near.sum()), np.median((A - B)[near], 0) if near.sum() else np.full(3, np.nan)


def summary(R, S):
    F = lambda x: max(float(x), .003); t = []
    for g in range(4):
        v = np.array([v for s in S for gg, v in R[s][0] if gg == g], float)
        if not len(v): t.append((np.nan, np.nan, 0)); continue
        q = np.nanmedian(v, 0); t.append((np.nanmean([abs(np.log2(F(q[i, 1, 0]) / F(q[i, 0, 0]))) for i in (0, 1)]), np.nanmean([abs((q[i, 1, 0] - q[i, 1, 1]) - (q[i, 0, 0] - q[i, 0, 1])) for i in (0, 1)]), len(v)))
    near = [s for s in S if R[s][3] >= 200]; return np.nanmean([x[0] for x in t[:3]]), np.nanmean([x[1] for x in t[:3]]), t[3][0], np.mean([R[s][1] for s in S]), np.mean([R[s][2] for s in near]) if near else np.nan, [x[2] for x in t]


if __name__ == "__main__":
    T = {}
    for d in sys.argv[1:]:
        for s in JUDGE + REPORT:
            z = np.load(glob.glob(f"{d}/{s}_*.npz")[0])
            for k, r in reals(s, z).items(): T.setdefault(k, {}).setdefault(Path(d).name, {})[s] = one(r, z["out"], z["core"], float(z["px_um"]))
    for k, V in T.items():
        print("\n##", k)
        for lb, S in (("判定 6 帧", JUDGE), ("去掉晃动 / 失焦 (4 帧)", CLEAN), ("只报告 2 帧", REPORT)):
            for n, R in V.items(): a, b, c, e, f, m = summary(R, S); print(f"{lb:16s} {n:5s} 小灯外圈 {a:.2f} 红圈 {b:.3f} 大灯 {c:.2f} | 全图 {e:.2f} 灯旁 {f:.2f} | 灯数 {m}")
        for s in JUDGE + REPORT: print("  ", s, "灯旁点", next(iter(V.values()))[s][3], " ".join(f"{n} ΔE {R[s][2]:.1f} ΔLab {np.round(R[s][4], 1).tolist()}" for n, R in V.items()))
