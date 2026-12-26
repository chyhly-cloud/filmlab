"""T69 第 2 节: 灯泡帧 (光源已知) 上 胶片镜头的眩光 ÷ 数码镜头的眩光, 红层单位。
胶片侧 = ../t68/bulb.py 解出的 g (与光晕按 γ 分开); 数码侧 = bulb.deglare 拟合的眩光场, 经同一几何与 S1 到同一格。
python3 bulb_glare.py EPFL目录 bulb.py的输出目录      (先对九帧跑 ../t68/bulb.py)"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t68")); import bulb


def job(a):
    d, out, sid = a; geo = json.load(open(bulb.HERE / "geometry.json")); eng = bulb.engine(d); M, _ = bulb.to_input(d); src, _ = bulb.source_maps(d); clean, _ = bulb.deglare(d)
    f = bulb.Frame(d, sid, clean, M, geo, eng); v = bulb.Frame(d, sid, {k: np.maximum(src[k] - clean[k], 0) for k in src}, M, geo, eng, real=f.real); C = {(t["s"], t["lo"]): t for t in json.load(open(f"{out}/{sid}.json"))["cells"]}
    return sid, [(nm, lo, C[nm, lo]["g"] / max(float(np.median(v.H0[q][:, 0])), 1e-9)) for nm, lo, hi, q in bulb.rings(f) if (nm, lo) in C]


if __name__ == "__main__":
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(3, maxtasksperchild=1) as p:
        for sid, o in p.imap(job, [(*sys.argv[1:3], s) for s in bulb.FRAMES]):
            v = np.array([t[2] for t in o]); up = np.array([t[2] for t in o if t[0] == "上"]); print(sid, "档 %d f/%d" % bulb.FRAMES[sid], "胶片 ÷ 数码 中位 %.2f 四分位 [%.2f, %.2f] 灯上方 %.2f" % (np.median(v), *np.quantile(v, [.25, .75]), np.median(up)), flush=True)
