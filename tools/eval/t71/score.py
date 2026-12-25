"""T71 判据 1–3 (docs/tasks/T71_SCAN_CHANNEL_CONTRAST.md 第 3 节): 16 帧 (T58 的 18 帧去掉参与测量的灰阶楔与 TE226)。
python3 score.py t62存档目录 t70存档目录 输出.json      (胶片段与 T70 相同, 直接用它的存档; 只重算扫描段)
消融 (只报告): t62_base + r = (1.077, 1, 0.854)。默认定光两边都用 18 帧留一重测的常数 (T58 / T07 的同一方法)。"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t70"))
from score import ALL, NIGHT, crossover, evaluate                        # noqa: E402
TEST = [s for s in ALL if s not in ("R1-17-18", "R1-20-21")]


def ablation(d62):
    """t62_base 加上在它自己的底片响应下量得的 r"""
    from filmlab import engine, generation
    generation.GENERATIONS["t62_r"] = (generation.GENERATIONS["t62_base"][0], generation.GENERATIONS["t62_base"][1] + ("lab_channel",), generation.GENERATIONS["t62_base"][2])
    for t in vars(generation).values():
        if isinstance(t, dict) and t is not generation.GENERATIONS and "t62_base" in t: t["t62_r"] = t["t62_base"]
    keep = engine.LAB_CHANNEL_CONTRAST; engine.LAB_CHANNEL_CONTRAST = (1.077, 1.0, 0.854)
    try: return evaluate([(d62, "t62_r", "t62_base")])
    finally: engine.LAB_CHANNEL_CONTRAST = keep


def main(d62, d70, out):
    res = evaluate([(d62, "t62_base", "t62_base"), (d70, "t71_base", "t70_base")]); res.update(ablation(d62)); json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
    A = res["t62_base"]; mean = lambda r, k, S=TEST: float(np.mean([r[k][s] for s in S])); nr = [s for s in TEST if A["near"][s] is not None]
    for n in ("t71_base", "t62_r"):
        B = res[n]; print("==", n, "" if n == "t71_base" else "(消融, 只报告)"); print("帧        X 基准  候选 | 最合适光号 ΔE 基准  候选 | 默认 ΔE (留一) 基准  候选")
        for s in TEST: print(f"{s:9s} {A['X'][s]:.3f}  {B['X'][s]:.3f} | {A['oracle'][s]:6.2f} {B['oracle'][s]:6.2f} | {A['loo'][s]:6.2f} {B['loo'][s]:6.2f}")
        xa, xb = mean(A, "X", NIGHT), mean(B, "X", NIGHT); dd = {s: B["loo"][s] - A["loo"][s] for s in TEST}; w = max(dd, key=dd.get); v = lambda ok: "通过" if ok else "不过"
        print(f"判据 1: 夜景 X {xa:.4f} → {xb:.4f} ({xb / xa - 1:+.1%}, 要求 ≤ −20%), 16 帧 {mean(A, 'X'):.4f} → {mean(B, 'X'):.4f}:", v(xb <= .8 * xa and mean(B, "X") <= mean(A, "X")))
        print(f"判据 2: 最合适光号 {mean(A, 'oracle'):.3f} → {mean(B, 'oracle'):.3f}:", v(mean(B, "oracle") <= mean(A, "oracle")))
        print(f"判据 3: 默认 (留一) {mean(A, 'loo'):.3f} → {mean(B, 'loo'):.3f}, 最大变差 {w} {dd[w]:+.2f}:", v(mean(B, "loo") <= mean(A, "loo") and dd[w] <= .8)); print(f"  只报告: 现行常数 {mean(A, 'now'):.3f} → {mean(B, 'now'):.3f}; 灯旁 (留一, {len(nr)} 帧) {mean(A, 'loo_near', nr):.2f} → {mean(B, 'loo_near', nr):.2f}; 常数 (18 帧)", {k: np.round(c, 4).tolist() for k, c in B["const"].items()})
    crossover(res, (("夜景", NIGHT), ("其余 8 帧", [s for s in TEST if s not in NIGHT])))


if __name__ == "__main__": main(*sys.argv[1:4])
