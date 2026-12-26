"""T77 第 12 节: 过曝门槛取堆积的真正下沿。
门槛: python3 clipfix.py thr RAW…      成片: FILMLAB_DATA=… python3 clipfix.py render 输出目录 长边 帧…  → <帧>_{0,1}.png = 现行 / 改正"""
import os, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore"); HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent), str(HERE.parent / "t73"), str(HERE)]


def thresholds(raw, fixed=True):
    data, col, black, thr = raw.raw_image_visible, raw.raw_colors_visible, np.asarray(raw.black_level_per_channel, float), np.full(4, np.inf)
    for c in range(4):
        v = data[col == c]
        if v.size == 0: continue
        mx = float(v.max()); rng = max(mx - black[c], 1.); vals, cnt = np.unique(v[v >= mx - .03 * rng], return_counts=True); vm = float(vals[np.argmax(cnt)]); tol = max(1., .002 * rng); top = int((v >= vm - tol).sum()); below = int(((v >= vm - 21 * tol) & (v < vm - tol)).sum()) / 20.
        if top >= 50 and top > 10. * max(below, 1.):
            t = vm - tol
            if fixed:
                full = np.bincount(np.round(v[v >= mx - .03 * rng] - np.floor(mx - .03 * rng)).astype(int)); base = np.floor(mx - .03 * rng); bg = max(float(np.median(full[1:len(full) // 2])), 1.); x = int(vm - base)
                while x > 0 and full[x - 1] > 5 * bg: x -= 1
                t = min(t, base + x)
            thr[c] = t
    return thr


def patch():
    """把 rawio.sensor_saturation 里的门槛换掉, 其余代码原样"""
    import inspect, textwrap; from filmlab import rawio
    s = inspect.getsource(rawio.sensor_saturation); a = s.index("    for c in range(4):"); b = s.index("    if not np.isfinite(thr).any():"); ns = rawio.__dict__; ns["_thr_fixed"] = thresholds
    exec(compile(s[:a] + "    thr = _thr_fixed(raw)\n" + s[b:], "sensor_saturation_fixed", "exec"), ns)


def job(a):
    out, size, sid, i = a
    if i: patch()
    import photo as P; from filmlab import generation as g; from filmlab.engine import Engine, Params; from PIL import Image
    g.use("t62_base"); m, kw, _ = P.setup(sid, size); e = Engine(Params(**kw)); Image.fromarray(P.srgb(e.scan(e.develop_negative(m)))).save(f"{out}/{sid}_{i}.png"); return a


if __name__ == "__main__":
    if sys.argv[1] == "thr":
        import rawpy
        for p in sys.argv[2:]:
            with rawpy.imread(p) as r: print(Path(p).name, "白电平", r.white_level, "原", thresholds(r, False), "改", thresholds(r))
    else:
        import multiprocessing as mp; out, size = sys.argv[2], int(sys.argv[3]); os.makedirs(out, exist_ok=True)
        with mp.get_context("spawn").Pool(3, maxtasksperchild=1) as p: print(len(list(p.imap_unordered(job, [(out, size, s, i) for s in sys.argv[4:] for i in (0, 1)]))), "完成")
