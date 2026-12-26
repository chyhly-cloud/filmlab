"""T65 诊断 (探索性, 不作判定): 青、蓝色相差来自亮度还是颜色; 逐帧实际校色与底片偏色。python3 diagnose.py 带修正目录 refit.json"""
import csv, json, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0), str(R0 / "tools/eval"), str(R0 / "tools/eval/t58")]
from refit import HOLD, TRAIN, load, timing          # noqa: E402
GEN, ALL = "t64_base", sorted(TRAIN + HOLD); HUES = (("红", 30), ("黄", 90), ("绿", 150), ("青", 210), ("蓝", 270))


def main(cam, js):
    import colour, oracle_timing as ot
    from filmlab import generation
    from filmlab.engine import LAB_MEASURED_COLOUR as T07, Engine, Params
    from filmlab.recipes import recipe
    generation.use(GEN); e = Engine(Params(**{**recipe("cinestill_800t"), "timing": "frame", "roll": None, "grain": 0})); X = json.load(open(js))["x"]
    F = {s: load(cam, s, GEN) for s in ALL}; note = {r["scene_id"]: r for r in csv.DictReader(open(R0 / "tools/eval/epfl_800t_manifest.csv"))}; print("清单列:", list(next(iter(note.values()))))
    P = {}
    for s, f in F.items():
        v = f["mean"] - e._lab_gray; cast = [float(v[0] - v[1]), float(v[2] - v[1])]; pr = [T07[c][0] - T07[c][1] * q for c, q in zip("RB", cast)]; P[s] = (cast, pr); k, r, b = X["cam/" + s]
        print(f"{s:9s} 偏色 R-G {cast[0]:+.3f} B-G {cast[1]:+.3f} | 实际 K {k:+.3f} R {r:+.3f} B {b:+.3f} | T07 预测 R {pr[0]:+.3f} B {pr[1]:+.3f} | 残差 R {r - pr[0]:+.3f} B {b - pr[1]:+.3f} | " + " ".join(str(note[s].get(c, ""))[:40] for c in ("description", "scene_type", "category", "light", "notes") if c in note[s]))

    def ev(sel):
        H = {h: [] for h, _ in HUES}; E = []
        for s, f in F.items():
            k, r, b = X["cam/" + s]; pr = P[s][1]; x = dict(K=k if "K" in sel else 0.0, R=r if "R" in sel else pr[0], B=b if "B" in sel else pr[1]); e.scanner.timing = timing(e, [0, 0], {"R": (x["R"], 0), "B": (x["B"], 0)}, x["K"])
            m, rc = ot.lab_lin(e.scanner.to_rgb(f["dc"])), f["rc"]; cr = np.hypot(rc[:, 1], rc[:, 2]); hr = np.degrees(np.arctan2(rc[:, 2], rc[:, 1])); dh = (np.degrees(np.arctan2(m[:, 2], m[:, 1])) - hr + 180) % 360 - 180; E.append(np.median(colour.delta_E(m, rc, method="CIE 2000")))
            for n, h0 in HUES:
                q = (np.abs((hr - h0 + 180) % 360 - 180) < 30) & (cr >= 10) & (rc[:, 0] > 5)
                if q.sum() >= 10: H[n].append((float(np.median(dh[q])), s))
        return np.mean(E), H
    for sel in ("", "K", "R", "B", "RB", "KRB"):
        E, H = ev(sel); print(f"逐帧对准 {sel or '无':4s} 格子 ΔE {E:.2f}  " + "  ".join(f"{n} {np.mean([v[0] for v in x]):+.0f}°(中位 {np.median([v[0] for v in x]):+.0f}°, 帧间 ±{np.std([v[0] for v in x]):.0f}°)" for n, x in H.items()))
    H = ev("")[1]; print("青 逐帧:", " ".join(f"{s}:{h:+.0f}" for h, s in H["青"])); print("蓝 逐帧:", " ".join(f"{s}:{h:+.0f}" for h, s in H["蓝"]))


if __name__ == "__main__": main(*sys.argv[1:3])
