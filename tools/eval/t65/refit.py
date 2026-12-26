"""T65: 冲印店校色常数 (T07 / T58 估计器) 用修正相机颜色之后的输入重测 (docs/tasks/T65_LAB_COLOUR_CAMERA.md)。
第一步: [CAMERA=1] GENERATION=t64_base FILMLAB_DATA=… python3 ../t32_epfl_trace.py 目录 18 帧   (带修正、不带修正各一个目录)
第二步: python3 refit.py 带修正目录 不带修正目录 输出.json"""
import json, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0), str(R0 / "tools/eval"), str(R0 / "tools/eval/t58")]
from refit import HOLD, TRAIN, load, timing          # noqa: E402  (T58 的划分、抽样与定光写法, 照抄)
GEN, ALL = "t64_base", TRAIN + HOLD
HUES = (("红", 30), ("黄", 90), ("绿", 150), ("青", 210), ("蓝", 270), ("品红", 330))


def main(cam, base, out):
    import colour, oracle_timing as ot
    from scipy.optimize import least_squares
    from filmlab import generation
    from filmlab.engine import LAB_MEASURED_COLOUR as T07, Engine, Params
    from filmlab.recipes import recipe
    generation.use(GEN); e = Engine(Params(**{**recipe("cinestill_800t"), "timing": "frame", "roll": None, "grain": 0}))
    D = {k: {s: load(d, s, GEN) for s in ALL} for k, d in (("cam", cam), ("base", base))}; X = {}
    for k, F in D.items():
        for s, f in F.items():
            v = f["mean"] - e._lab_gray; f["cast"] = [float(v[0] - v[1]), float(v[2] - v[1])]; keep = f["rc"][:, 0] > 5

            def render(x):
                e.scanner.timing = timing(e, [0, 0], {"R": (x[1], 0), "B": (x[2], 0)}, x[0]); return ot.lab_lin(e.scanner.to_rgb(f["dc"]))
            X[k, s] = least_squares(lambda x: np.nan_to_num((render(x) - f["rc"])[keep].ravel(), nan=50.0), [0.0, 0, 0], loss="soft_l1", f_scale=5.0).x

    def fit(k, S):
        o = {}
        for j, c in enumerate("RB"):
            b, a = np.polyfit([D[k][s]["cast"][j] for s in S], [X[k, s][j + 1] for s in S], 1); o[c] = (float(a), float(-b))
        return o

    print("== 机制预测 (P1 蓝, P2 红): 18 帧留一, 由底片偏色预测 O1 校色")
    res = {"const": {}, "x": {f"{k}/{s}": v.tolist() for (k, s), v in X.items()}, "mech": {}, "frames": {}}
    for j, c in enumerate("RB"):
        for k in ("base", "cam"):
            x = np.array([D[k][s]["cast"][j] for s in ALL]); y = np.array([X[k, s][j + 1] for s in ALL])
            p = np.array([(lambda q: q[0] - q[1] * D[k][s]["cast"][j])(fit(k, [t for t in ALL if t != s])[c]) for s in ALL]); old = T07[c][0] - T07[c][1] * x
            r = dict(rmse=float(np.sqrt(((p - y) ** 2).mean())), const=float(np.sqrt(((y - (y.sum() - y) / (len(y) - 1)) ** 2).mean())), t07=float(np.sqrt(((old - y) ** 2).mean())), bias=float((old - y).mean()), r=float(np.corrcoef(x, y)[0, 1]), sd=float(y.std()))
            res["mech"][f"{c}/{k}"] = r; print(c, {"base": "未修正", "cam": "修正后"}[k], f"留一 RMSE {r['rmse']:.4f}  只用常数 {r['const']:.4f}  T07 常数 {r['t07']:.4f} (偏 {r['bias']:+.3f})  r {r['r']:+.2f}  实际校色的离散 {r['sd']:.3f}")
    for k in ("base", "cam"): res["const"][k] = dict(train=fit(k, TRAIN), all=fit(k, ALL))
    print("常数 (a, k): T07", {c: tuple(round(v, 3) for v in T07[c]) for c in "RB"}); [print("    ", k, n, {c: tuple(round(v, 3) for v in q[c]) for c in "RB"}) for k, d in res["const"].items() for n, q in d.items()]

    def score(k, s, const):
        f = D[k][s]; e.scanner.timing = timing(e, f["cast"], const); M = ot.lab_lin(e.scanner.to_rgb(f["dn"])); dE = colour.delta_E(M, f["real"], method="CIE 2000")
        m, r = ot.lab_lin(e.scanner.to_rgb(f["dc"])), f["rc"]; cr, cm = np.hypot(r[:, 1], r[:, 2]), np.hypot(m[:, 1], m[:, 2]); hr = np.degrees(np.arctan2(r[:, 2], r[:, 1])); dh = (np.degrees(np.arctan2(m[:, 2], m[:, 1])) - hr + 180) % 360 - 180; h = {}
        for n, h0 in HUES:
            q = (np.abs((hr - h0 + 180) % 360 - 180) < 30) & (cr >= 10) & (r[:, 0] > 5)
            if q.sum() >= 10: h[n] = (float(np.median(dh[q])), float(np.median(cm[q] / cr[q])))
        return dict(all=float(np.median(dE)), near=float(np.median(dE[f["near"]])) if f["near"].sum() > 200 else None, hue=h)
    V = {"A": ("cam", lambda s: T07), "B_train": ("cam", lambda s: res["const"]["cam"]["train"]), "B_loo": ("cam", lambda s: fit("cam", [t for t in ALL if t != s])),
         "A_nocam": ("base", lambda s: T07), "B_nocam": ("base", lambda s: fit("cam", [t for t in ALL if t != s])), "base_loo": ("base", lambda s: fit("base", [t for t in ALL if t != s])),
         "O1": ("cam", None)}
    for n, (k, g) in V.items():
        if g is None:
            o = {}
            for s in ALL: x = X[k, s]; f0 = D[k][s]["cast"]; D[k][s]["cast"] = [0.0, 0.0]; o[s] = score(k, s, {"R": (x[1], 0), "B": (x[2], 0)}); D[k][s]["cast"] = f0
            res["frames"][n] = o
        else: res["frames"][n] = {s: score(k, s, g(s)) for s in ALL}
    for n, r in res["frames"].items():
        A = res["frames"]["A_nocam" if "nocam" in n or n == "base_loo" else "A"]; near = [s for s in ALL if A[s]["near"] is not None]; d = {s: r[s]["all"] - A[s]["all"] for s in ALL}; w = max(d, key=d.get)
        H = {h: [r[s]["hue"][h] for s in ALL if h in r[s]["hue"]] for h, _ in HUES}
        print(f"{n:9s} 18帧 {np.mean([r[s]['all'] for s in ALL]):.3f} 训练 {np.mean([r[s]['all'] for s in TRAIN]):.3f} 留出 {np.mean([r[s]['all'] for s in HOLD]):.3f} 灯旁 {np.mean([r[s]['near'] for s in near]):.3f} 最差 {w} {d[w]:+.2f} | " + "  ".join(f"{h} {np.mean([v[0] for v in x]):+.0f}° ×{np.mean([v[1] for v in x]):.2f}({len(x)})" for h, x in H.items() if x))
    print("逐帧 A / B_loo:", {s: (round(res["frames"]["A"][s]["all"], 1), round(res["frames"]["B_loo"][s]["all"], 1)) for s in ALL}); json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__": main(*sys.argv[1:4])
