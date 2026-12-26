"""T59 判定: python3 judge.py 基准存档 候选存档 (docs/tasks/T59_SMALL_LAMP_HALO.md 第 3 节)。灯芯掩码与环带同 small_lamps.py。"""
import sys, glob, warnings
import numpy as np
from pathlib import Path
from scipy.ndimage import label, distance_transform_edt, uniform_filter
warnings.filterwarnings("ignore")
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0 / "tools/eval"), str(R0)]
import colour, oracle_timing as ot
JUDGE = ["R1-00-1", "R1-01-2", "R1-02-3", "R1-04-5", "R1-05-6", "R1-06-7"]; REPORT = ["R1-03-4", "R1-07-8"]
RINGS = [(130, 200), (200, 300)]; SIZES = [(0, 40), (40, 80), (80, 160), (160, 1e9)]


def lamps(d, sid):
    z = np.load(glob.glob(f"{d}/{sid}_*.npz")[0]); px = float(z["px_um"]); core = z["core"]; real, out = z["real"], z["out"]
    lab, n = label(core, np.ones((3, 3))); dist, idx = distance_transform_edt(~core, return_indices=True); own = lab[idx[0], idx[1]]; dist *= px
    area = np.bincount(lab.ravel(), minlength=n + 1); o = np.argsort(own.ravel()); st = np.searchsorted(own.ravel()[o], np.arange(n + 2))
    rr, oo, dd = real.reshape(-1, 3)[o], out.reshape(-1, 3)[o], dist.ravel()[o]; res = []
    for k in range(1, n + 1):
        s = slice(st[k], st[k + 1]); r, m, d1 = rr[s], oo[s], dd[s]; ok = np.isfinite(r).all(-1); r, m, d1 = r[ok], m[ok], d1[ok]
        far = (d1 > 450) & (d1 < 700)
        if far.sum() < 40: continue
        b = [np.median(a[far], 0) for a in (r, m)]
        if b[0].max() > 0.25: continue
        D = 2 * np.sqrt(area[k] * px * px / np.pi); g = next(i for i, (a, c) in enumerate(SIZES) if a <= D < c); v = []
        for a, c in RINGS:
            q = (d1 >= a) & (d1 < c)
            v.append([np.median(r[q], 0) - b[0], np.median(m[q], 0) - b[1]] if q.sum() >= 4 else np.full((2, 3), np.nan))
        res.append((g, v))
    f = lambda a: ot.lab_lin(np.stack([uniform_filter(np.nan_to_num(a[..., c].astype(float)), 5) for c in range(3)], -1)[2::4, 2::4])
    ok = (uniform_filter(np.isfinite(real).all(-1).astype(float), 5) > .999) & ~core; ok = ok[2::4, 2::4]
    dE = colour.delta_E(f(out), f(real), method="CIE 2000"); near = ok & (dist[2::4, 2::4] < 500)
    return res, float(np.median(dE[ok])), float(np.median(dE[near]))


A, B = ({s: lamps(d, s) for s in JUDGE + REPORT} for d in sys.argv[1:3]); F = lambda x: max(float(x), 0.003)
tot = {}
for g, sz in enumerate(SIZES):
    for n, X in (("基准", A), ("候选", B)):
        v = np.array([v for s in JUDGE for gg, v in X[s][0] if gg == g], float); q = np.nanmedian(v, 0)
        lr = np.mean([abs(np.log2(F(q[i, 1, 0]) / F(q[i, 0, 0]))) for i in (0, 1)]); ex = np.mean([abs((q[i, 1, 0] - q[i, 1, 1]) - (q[i, 0, 0] - q[i, 0, 1])) for i in (0, 1)])
        tot.setdefault(n, []).append((lr, ex))
        print(f"直径 {sz[0]:>3}+ µm n={len(v):3d} {n} | R 增量 真实 {q[0,0,0]:+.3f} {q[1,0,0]:+.3f} 模型 {q[0,1,0]:+.3f} {q[1,1,0]:+.3f} | R−G 真实 {q[0,0,0]-q[0,0,1]:+.3f} {q[1,0,0]-q[1,0,1]:+.3f} 模型 {q[0,1,0]-q[0,1,1]:+.3f} {q[1,1,0]-q[1,1,1]:+.3f} | |log2| {lr:.2f} 红圈差 {ex:.3f}")
for n in tot: print(n, "小灯 |log2| %.2f 红圈差 %.3f  大灯 |log2| %.2f" % (*np.mean(tot[n][:3], 0), tot[n][3][0]))
for n, S in (("判定帧", JUDGE), ("只报告", REPORT)):
    print(n, "全图 ΔE %.2f → %.2f  灯旁 %.2f → %.2f" % tuple(np.mean([X[s][i] for s in S]) for i in (1, 2) for X in (A, B)), {s: (round(A[s][2], 1), round(B[s][2], 1)) for s in S})
