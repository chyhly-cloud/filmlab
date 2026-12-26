"""T63: 对称口径的各色相彩度比。按模型还是按真实的色相 / 彩度挑格子, 都会把比值推向自己一边 (回归均值); 这里按两者 ab 的中点分组。
python3 symmetric.py 代际 存档目录…   默认定光与 O1 定光两种, 24 px 格子, 中点 C* ≥ 10, 帧内 ln(C*模型 / C*真实) 中位, 帧间平均与按帧自助法 90% 区间。"""
import glob, os, sys, warnings
import numpy as np
from pathlib import Path
warnings.filterwarnings("ignore")
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0 / "tools/eval"), str(R0)]
HUES = (("红", 30), ("黄", 90), ("绿", 150), ("青", 210), ("蓝", 270), ("品红", 330)); NIGHT = {f"R1-0{i}-{i + 1}" for i in range(8)}


def job(a):
    import oracle_timing as ot, t42_sat as ts, t42_chain as tc
    gen, d, sid = a; z = np.load(f"{d}/{sid}_{gen}.npz"); ok = np.isfinite(z["real"]).all(-1) & np.isfinite(z["Dn"]).all(-1) & ~z["core"] & (z["halo_frac"].astype(float).max(-1) < .2)
    A = ts.cells(np.concatenate([z["out"], z["real"]], -1).astype(float), ok); R1, M1 = ot.lab_lin(A[:, 3:]), ot.lab_lin(A[:, :3]); k = R1[:, 0] > 5; R2, M2, _, _ = ts.lab_o1(z, tc.engine(gen, sid)); return sid, {"默认": (R1[k], M1[k]), "O1": (R2, M2)}


if __name__ == "__main__":
    import multiprocessing as mp
    gen, dirs = sys.argv[1], sys.argv[2:]; ids = sorted(os.path.basename(f).rsplit("_" + gen, 1)[0] for f in glob.glob(f"{dirs[0]}/*_{gen}.npz")); rng = np.random.default_rng(0)
    with mp.get_context("spawn").Pool(4) as p: res = {d: dict(p.map(job, [(gen, d, s) for s in ids], chunksize=1)) for d in dirs}
    for d in dirs:
        for tm in ("默认", "O1"):
            print(f"\n{os.path.basename(d)} {tm}定光   (真实分组 / 模型分组 只作对照)")
            for n, h0 in HUES:
                sec = lambda q: (abs((np.degrees(np.arctan2(q[:, 2], q[:, 1])) - h0 + 180) % 360 - 180) < 30) & (np.hypot(q[:, 1], q[:, 2]) >= 10); v = {"mid": [], "real": [], "model": []}; dh = []; ngt = []
                for s in ids:
                    R, M = res[d][s][tm]; r, m = np.hypot(R[:, 1], R[:, 2]), np.hypot(M[:, 1], M[:, 2]); l = np.log(np.maximum(m, .5) / np.maximum(r, .5))
                    for t, q in (("mid", (R + M) / 2), ("real", R), ("model", M)):
                        k = sec(q)
                        if k.sum() >= 10:
                            v[t].append(np.median(l[k]))
                            if t == "mid": x = np.degrees(np.arctan2(M[k, 2], M[k, 1]) - np.arctan2(R[k, 2], R[k, 1])); dh.append(np.median((x + 180) % 360 - 180)); ngt.append(s in NIGHT)
                x = np.array(v["mid"]); f = lambda q: f"{np.exp(np.mean(q)):.2f}" if len(q) else " —  "
                if not len(x): print(n, "—"); continue
                b = np.exp(np.mean(rng.choice(x, (4000, len(x))), 1)); ng = np.array(ngt); print(f"{n:3s} {len(x):2d} 帧  对称 {f(x)} [{np.quantile(b, .05):.2f}, {np.quantile(b, .95):.2f}]  夜 {f(x[ng])}({ng.sum()}) 室内 {f(x[~ng])}({(~ng).sum()})  色相差 {np.mean(dh):+.0f}°   | 真实 {f(v['real'])}  模型 {f(v['model'])}")
