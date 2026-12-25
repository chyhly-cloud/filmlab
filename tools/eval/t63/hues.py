"""T63: 用 T42 的两种口径核对各色相的彩度 (t42_sat.py 的 A 与 B; 不需要 Status M 表)。python3 hues.py 代际 存档目录…
A = O1 定光后 Lab C* 模型 / 真实, 按真实色相; B = 等效曝光彩度 模型 / 真实, 按胶片曝光色相 (第一个目录的 logH 决定像素、色相与分母)。"""
import glob, os, sys, warnings
import numpy as np
from pathlib import Path
warnings.filterwarnings("ignore")
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0 / "tools/eval"), str(R0)]


def job(a):
    import t42_sat as ts, t42_chain as tc
    gen, dirs, sid = a; ref = None; out = []
    for d in dirs:
        z, q = ts.load(f"{d}/{sid}_{gen}.npz"); eng = tc.engine(gen, sid); R, M, _, _ = ts.lab_o1(z, eng); lh = q["logH"] - tc.G0; ok = q["ok"]
        if ref is None:
            v = lh[ok] - lh[ok].mean(-1, keepdims=True); b = lh[ok].mean(-1) > -1.0; h, x, y = np.histogram2d(v[b][:, 0] - v[b][:, 1], v[b][:, 2] - v[b][:, 1], bins=60, range=[[-1.5, 1.5]] * 2)
            i, j = np.unravel_index(np.argmax(h), h.shape); k = (abs(v[b][:, 0] - v[b][:, 1] - (x[i] + x[i + 1]) / 2) < .05) & (abs(v[b][:, 2] - v[b][:, 1] - (y[j] + y[j + 1]) / 2) < .05); ref = (np.median(v[b][k], 0), ok, lh)
        v0, ok0, lh0 = ref; ok = ok & ok0; l0 = lh0[ok] - v0; l = lh[ok] - v0; neu = np.ptp(l0, -1) < ts.TOL; e = {}
        for w in ("real", "out"):
            e[w] = np.full(l.shape, np.nan)
            for c in range(3):
                tr = ts.emp_transfer(lh0[ok][neu][:, c], q[w][ok][neu][:, c]) if neu.sum() >= 200 else None
                if tr is not None: e[w][:, c] = ts.emp_equiv(tr, q[w][ok][:, c]) - v0[c]
        c0, hu = np.ptp(l0, -1), tc.hue(l0); hr = np.degrees(np.arctan2(R[:, 2], R[:, 1])) % 360; Cr, Cm = np.hypot(R[:, 1], R[:, 2]), np.hypot(M[:, 1], M[:, 2]); hm = np.degrees(np.arctan2(M[:, 2], M[:, 1])); r = {}
        for n, hL, hE in (("红", 30, 0), ("黄", 90, 60), ("绿", 150, 120), ("青", 210, 180), ("蓝", 270, 240), ("品红", 330, 300)):
            sec = lambda h, h0: abs((h - h0 + 180) % 360 - 180) < 30; m = sec(hr, hL) & (Cr >= 10)
            if m.sum() >= 10: r["A", n] = np.median(Cm[m] / Cr[m]); r["h", n] = np.median((hm[m] - hr[m] + 180) % 360 - 180)
            m = sec(hu, hE) & (c0 >= .25) & (c0 < 3) & np.isfinite(e["real"]).all(-1) & np.isfinite(e["out"]).all(-1)
            if m.sum() >= 100:
                r["B", n] = np.median(np.ptp(e["out"][m], -1) / c0[m]) / np.median(np.ptp(e["real"][m], -1) / c0[m])
                for c in range(3): r["RGB"[c] + "差", n] = np.median(e["out"][m][:, c] - e["real"][m][:, c])
        out.append(r)
    return out


if __name__ == "__main__":
    import multiprocessing as mp
    gen, dirs = sys.argv[1], sys.argv[2:]; ids = sorted(os.path.basename(f).rsplit("_" + gen, 1)[0] for f in glob.glob(f"{dirs[0]}/*_{gen}.npz"))
    with mp.get_context("spawn").Pool(4) as p: res = p.map(job, [(gen, dirs, s) for s in ids], chunksize=1)
    for i, d in enumerate(dirs):
        print("\n" + d); print("项    " + "  ".join(f"{n:>9s}" for n in "红 黄 绿 青 蓝 品红".split()))
        for t in ("A", "h", "B", "R差", "G差", "B差"):
            v = [[r[i][t, n] for r in res if (t, n) in r[i]] for n in "红 黄 绿 青 蓝 品红".split()]; print(f"{t:4s} " + "  ".join(f"{np.median(x):+.2f}({len(x):2d})" if x else "    —    " for x in v))
