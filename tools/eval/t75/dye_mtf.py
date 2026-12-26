"""T75: 5219_a 只改红色吸收染料的用量 (其余不动) → 红绿蓝 MTF、快青层光晕 (同一次光子追踪, w = 1)。"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from film800t import joint as J, optics as O                                                                                   # noqa: E402

if __name__ == "__main__":
    from multiprocessing import get_context
    v = J.start("5219_a"); J._dyes("CD-3"); J.official_grain(); O.official_sensitivity(); O.mask_density(); i = J.IX["吸收染料 R"]; shapes = None
    with get_context("fork").Pool(4) as p:
        for _ in range(3): b = J.build(v); shapes, _e = J.reshape(b, J.optics(p, [b], shapes, 50_000)[0], shapes)
        ds = (float(np.exp(v[i])), .30, .12, .06, .001); bs = [J.build(np.where(np.arange(len(v)) == i, np.log(d), v)) for d in ds]; A = J.optics(p, bs, shapes, 200_000)
    print("频率", J.F_MTF.tolist()); print("官方 红", J.MTF[0].tolist())
    for d, b, a in zip(ds, bs, A): ab, om = J.condense(b, a); f, k = J.make(b, ab); m = J.mtf(f, k, om); print(f"红染料 {d:.3f} D | 红 MTF {m[0].round(2).tolist()} | ÷ 官方 (30–70 c/mm) {np.mean(m[0][3:] / J.MTF[0][3:]):.2f} | 光学 MTF 快青 50 c/mm {om['快青'][5]:.2f} | 快青光晕 {np.exp(J.halo(b, a)[0]):.4f}", flush=True)
