"""T71 第 1.1 节: 由同一卷上的三张中性卡量冲印店扫描的各通道反差 r (docs/tasks/T71_SCAN_CHANNEL_CONTRAST.md)。
python3 ramps.py EPFL目录 输出.npz      (目录含 film/ digital/, 由 ../fetch_epfl.py 下载; 几何 ../t68/cards.json)
每张卡放开整体曝光 EV 与三个光号; 三张卡共用 r_R、r_B (绿 = 1, 支点 = 设计中灰)。只用绿编码值 ≥ 0.15 的灰块, 按 1/4 档合并。"""
import os, sys, warnings
from dataclasses import replace
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0), str(R0 / "tools/eval"), str(R0 / "tools/eval/t68")]
import bulb, cards                                                       # noqa: E402
from scipy.optimize import least_squares                                 # noqa: E402
CARD = {"楔": ("R1-17-18", 14), "ISO": ("R1-18-19", 14), "TE226": ("R1-20-21", 12)}
LO = .15; enc = lambda v: np.where(v <= .0031308, 12.92 * v, 1.055 * np.clip(v, 1e-9, None) ** (1 / 2.4) - .055)


def measure(d, out, glare=(.6, 1.0, 0.0)):
    """灰块的层曝光 (各眩光倍数) 与扫描线性值"""
    e = cards.engine(d); M, _ = bulb.to_input(d); o, P = {}, {}
    for g in glare:
        for k, (sid, er) in CARD.items():
            H, real = cards.exposures(d, sid, e, M, g)
            if k not in P: P[k] = [(s, q) for s, q in cards.patches(H, er=er) if k != "TE226" or 1230 < (s[0].start + s[0].stop) / 2 < 1420]      # TE226 只取底行灰阶
            o[f"{k}_{g:g}_H"] = np.array([H[s][q].mean(0) for s, q in P[k]]); o[f"{k}_y"] = np.array([real[s][q].mean(0) for s, q in P[k]])
    np.savez(out, **o)


class Film:
    def __init__(s, d, gen, T=3000):
        from filmlab import camera, generation
        from filmlab.engine import Engine, Params
        from filmlab.recipes import recipe
        generation.use(gen); c = camera.for_raw(f"{d}/digital/P1480{bulb.RAW[2]}.RW2")
        s.eng = Engine(Params(**{**recipe("cinestill_800t"), "camera": c, "timing": "frame", "roll": None, "grain": 0, "scene_lights": None, "scene_illuminant": f"BB{T}"})); s.px = cards.PX; s.t0 = s.eng._lab_base

    def out(s, H, K, r, c=1.0):
        """层曝光 → 扫描编码值。t0 里已有的通道斜率 (t71_base) 会叠加, 所以只用于没有 lab_channel 的代际。"""
        g = s.eng._lab_gray; D = bulb.Frame.dn_of(s, H); s.eng.scanner.timing = replace(s.t0, K=np.asarray(s.t0.K, float) + K, M=(np.zeros(3), np.ones(3)))
        return enc(np.clip(s.eng.scanner.to_rgb(g + (D - g) * np.asarray(r) * c), 1e-6, 1))


def binned(h, y):
    b = np.floor(np.log2(h[:, 1]) * 4).astype(int); u = np.unique(b); h, y = np.array([np.exp(np.log(h[b == k]).mean(0)) for k in u]), enc(np.array([y[b == k].mean(0) for k in u])); q = y[:, 1] >= LO; return h[q], y[q]


def solve(f, T, free_r=True, free_s=False):
    ks = list(T); n = 4 * len(ks)
    par = lambda p: ([1 + p[n], 1, 1 + p[n + 1]] if free_r else [1, 1, 1], 1 + p[-1] if free_s else 1.0)

    def res(p): r, c = par(p); return np.concatenate([((f.out(T[k][0] * 2.0 ** p[4 * i], p[4 * i + 1:4 * i + 4], r, c) - T[k][1]) / np.sqrt(len(T[k][1]))).ravel() for i, k in enumerate(ks)] + [.02 * p[0:n:4]])
    b = min((least_squares(res, np.r_[np.tile([v, v * .15, v * .15, v * .15], len(ks)), np.zeros(2 * free_r + free_s)], diff_step=1e-3) for v in (-1.5, -.5, .5)), key=lambda s: s.cost); r, c = par(b.x)
    return r, c, {k: float(np.sqrt(((f.out(T[k][0] * 2.0 ** b.x[4 * i], b.x[4 * i + 1:4 * i + 4], r, c) - T[k][1]) ** 2).mean())) for i, k in enumerate(ks)}, b.x[0:n:4]


if __name__ == "__main__":
    d, f = sys.argv[1:3]
    if not os.path.exists(f): measure(d, f)
    z = np.load(f); FF = {g: Film(d, g) for g in ("t62_base", "t70_base")}
    for gl in ("0.6", "1", "0"):
        T = {k: binned(z[f"{k}_{gl}_H"], z[f"{k}_y"]) for k in CARD}; print("减数码眩光 ×", gl)
        for g, m in FF.items():
            for a in ((False, False), (True, False), (True, True)): r, c, e, ev = solve(m, T, *a); print(f"  {g} r {r[0]:.3f} / 1 / {r[2]:.3f} s {c:.3f} | RMS", " ".join(f"{k} {v:.4f}" for k, v in e.items()), "| EV", ev.round(2))
            print("   单卡 r_R / r_B / 比:", " | ".join(f"{k} {r[0]:.3f} {r[2]:.3f} {r[2] / r[0]:.3f}" for k in CARD for r in [solve(m, {k: T[k]})[0]]), flush=True)
