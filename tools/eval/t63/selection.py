"""T63: 同一批数据, 只换"挑哪些格子 / 像素"的依据, 各色相的彩度比 (模型 / 真实)。python3 selection.py 代际 存档目录
A = O1 定光 Lab C* (24 px 格子, T42 第 2.1 节); B = 单通道传递反查的等效曝光彩度 (T42 第 2.2 节)。
分组依据: 曝光 = 模型的胶片曝光 (T42 的做法), 真实 = 真实一侧, 对称 = 两者中点。每帧中位, 各帧平均 (几何), 按帧自助法 90% 区间。"""
import glob, os, sys, warnings
import numpy as np
from pathlib import Path
warnings.filterwarnings("ignore")
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0 / "tools/eval"), str(R0)]
N = "红 黄 绿 青 蓝 品红".split(); sec = lambda h, h0: abs((h - h0 + 180) % 360 - 180) < 30


def job(a):
    import t42_sat as ts, t42_chain as tc
    gen, d, sid = a; z, q = ts.load(f"{d}/{sid}_{gen}.npz"); ok = q["ok"]; l = (q["logH"] - tc.G0)[ok][::4]; v = l - l.mean(-1, keepdims=True); b = l.mean(-1) > -1.0; r = {}
    h, x, y = np.histogram2d(v[b][:, 0] - v[b][:, 1], v[b][:, 2] - v[b][:, 1], bins=60, range=[[-1.5, 1.5]] * 2); i, j = np.unravel_index(np.argmax(h), h.shape)
    k = (abs(v[b][:, 0] - v[b][:, 1] - (x[i] + x[i + 1]) / 2) < .05) & (abs(v[b][:, 2] - v[b][:, 1] - (y[j] + y[j + 1]) / 2) < .05); v0 = np.median(v[b][k], 0); l = l - v0
    R, M, _, L = ts.lab_o1(z, tc.engine(gen, sid)); L = L - tc.G0 - v0; ab = lambda p: (np.degrees(np.arctan2(p[:, 2], p[:, 1])) % 360, np.hypot(p[:, 1], p[:, 2])); Cr, Cm = np.maximum(ab(R)[1], .5), np.maximum(ab(M)[1], .5)
    neu = np.ptp(l, -1) < ts.TOL; e = {w: np.full(l.shape, np.nan) for w in ("real", "out")}
    for w in e:
        for c in range(3):
            tr = ts.emp_transfer((l + v0)[neu][:, c], q[w][ok][::4][neu][:, c]) if neu.sum() >= 200 else None
            if tr is not None: e[w][:, c] = ts.emp_equiv(tr, q[w][ok][::4][:, c]) - v0[c]
    f = np.isfinite(e["real"]).all(-1) & np.isfinite(e["out"]).all(-1); er, eo, lf = e["real"][f], e["out"][f], l[f]; rB = np.log(np.maximum(np.ptp(eo, -1), .02) / np.maximum(np.ptp(er, -1), .02))
    for i, n in enumerate(N):
        for t, hh, c, lo in (("曝光", tc.hue(L), np.ptp(L, -1), .1), ("真实", *ab(R), 10), ("对称", *ab((R + M) / 2), 10)):
            m = sec(hh, 60 * i + (0 if t == "曝光" else 30)) & (c >= lo) & (R[:, 0] > 10)
            if m.sum() >= 10: r["A", t, n] = np.median(np.log(Cm[m] / Cr[m]))
        for t, p in (("曝光", lf), ("真实", er), ("对称", (er + eo) / 2)):
            m = sec(tc.hue(p), 60 * i) & (np.ptp(p, -1) >= .25) & (np.ptp(p, -1) < 3)
            if m.sum() >= 50: r["B", t, n] = np.median(rB[m])
    return r


if __name__ == "__main__":
    import multiprocessing as mp
    gen, d = sys.argv[1:3]; ids = sorted(os.path.basename(f).rsplit("_" + gen, 1)[0] for f in glob.glob(f"{d}/*_{gen}.npz")); rng = np.random.default_rng(0)
    with mp.get_context("spawn").Pool(4) as p: res = p.map(job, [(gen, d, s) for s in ids], chunksize=1)
    print(os.path.basename(d), gen)
    for ms in "AB":
        for t in ("曝光", "真实", "对称"):
            o = []
            for n in N:
                x = np.array([r[ms, t, n] for r in res if (ms, t, n) in r]); b = np.exp(rng.choice(x, (4000, len(x))).mean(1)) if len(x) else 0
                o.append(f"{n} {np.exp(x.mean()):.2f} [{np.quantile(b, .05):.2f},{np.quantile(b, .95):.2f}]({len(x)})" if len(x) else f"{n} —")
            print(ms, t, "  ".join(o))
