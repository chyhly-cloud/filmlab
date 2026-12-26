"""T75 第 10 节 (诊断, 无判据): 5219_d 的青层逐项换回样品 200 的值, 看快青层光晕被哪一项压低。"""
import sys
from dataclasses import replace
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from film800t import joint as J, optics as O, recipe as R                                                                      # noqa: E402

CY = ("快青", "中青", "慢青")
if __name__ == "__main__":
    from multiprocessing import get_context
    v = J.start("5219_d"); J._dyes("CD-3"); O.official_sensitivity(); O.mask_density(); b = J.build(v); old = {l.name: l for l in R.STACK}
    def swap(sub=False, size=False, ag=False):
        out = []
        for l in b["stack"]:
            if l.name in CY:
                m = old[l.name].crystals[0]; c = l.crystals[0]; rest = () if sub else l.crystals[1:]
                l = replace(l, crystals=(replace(c, D=m.D if size else c.D, t=m.t if size else c.t, ag=m.ag if ag else c.ag),) + rest)
            out.append(l)
        return tuple(out)
    cases = [("5219_d", {}), ("去掉亚微米晶体", dict(sub=True)), ("晶体尺寸 → 样品 200", dict(size=True)), ("平板银量 → 样品 200", dict(ag=True)), ("三项都换", dict(sub=True, size=True, ag=True))]
    with get_context("fork").Pool(4) as p:
        for n, kw in cases:
            q = dict(b, stack=swap(**kw)); sh = None
            for _ in range(3): sh, _e = J.reshape(q, J.optics(p, [q], sh, 30_000)[0], sh)
            A = J.optics(p, [q], sh, 300_000)[0]; print(f"{n:20s} 红银 {J.total_silver(q['stack'])['R']:.2f} | 快青光晕 {np.exp(J.halo(q, A)[0]):.4f} 慢青 {np.exp(J.halo(q, A, layer='慢青')[0]):.3f}", flush=True)
